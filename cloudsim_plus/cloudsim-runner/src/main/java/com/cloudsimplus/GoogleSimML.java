package com.cloudsimplus;

import org.cloudsimplus.brokers.DatacenterBroker;
import org.cloudsimplus.builders.tables.CloudletsTableBuilder;
import org.cloudsimplus.builders.tables.TextTableColumn;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.placementpolicies.VmPlacementPolicy;
import org.cloudsimplus.placementpolicies.VmPlacementPolicySimple;
import org.cloudsimplus.resources.CoreCapacity;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerTimeShared;
import org.cloudsimplus.schedulers.vm.VmSchedulerTimeShared;
import org.cloudsimplus.traces.google.GoogleMachineEventsTraceReader;
import org.cloudsimplus.traces.google.GoogleTaskEventsTraceReader;
import org.cloudsimplus.traces.google.MachineEvent;
import org.cloudsimplus.traces.google.TaskEvent;
import org.cloudsimplus.traces.google.TaskVmRequest;
import org.cloudsimplus.utilizationmodels.UtilizationModel;
import org.cloudsimplus.utilizationmodels.UtilizationModelDynamic;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * CloudSim Plus simulation of the Google Cluster Trace integrated with our
 * Python Two-Stage ML {@code energy_placement} service over HTTP REST ({@code POST /place}).
 *
 * <p>Workflow:
 * <ol>
 *   <li>Connects to (or automatically starts) the Python {@code energy_placement} REST bridge on port 8765.</li>
 *   <li>Places all 1,262 trace tasks chronologically by calling {@code POST /place} with live host states.</li>
 *   <li>Runs the full CloudSim Plus 9.0.0 discrete-event simulation with sleeping hosts in standby mode (30 W)
 *       and active hosts running consolidated VMs/Cloudlets under {@link PowerModelGoogleNonLinearTst}.</li>
 *   <li>Writes full logs to {@code cloudsim_plus/GoogleSim_ML_log.txt} and prints a side-by-side comparison
 *       against the Baseline run ({@code cloudsim_plus/GoogleSim_log.txt}).</li>
 * </ol>
 */
public class GoogleSimML {
    private static final String MACHINE_EVENTS_FILE = "workload/google-traces/machine-events-sample.csv";
    private static final String TASK_EVENTS_FILE = "workload/google-traces/task-events-sample.csv";
    private static final String POWER_CONFIG_FILE = "workload/google-traces/power_model_config.json";
    private static final String PLACEMENT_API_BASE = "http://127.0.0.1:8765";

    private static final int MAX_CORES = 8;
    private static final long MAX_RAM = 16384;        // 16 GB
    private static final long HOST_STORAGE = 1000000; // 1 TB
    private static final long HOST_BW = 10000;        // 10 Gbps
    private static final double MIPS = 1000;

    private static final double PLACEMENT_CORE_MIPS = 200.0;
    private static final double PLACEMENT_RAM_SCALE = 0.2;

    private static final long VM_BW = 100;
    private static final long VM_SIZE = 1000;
    private static final int CLOUDLET_LENGTH = -10_000;
    private static final long CLOUDLET_FILE_SIZE = 1024;

    private double pIdle = 100.0;
    private double pBusy = 200.0;
    private double pSleep = 30.0;
    private double rParam = 1.4;
    private double alpha = 1.0;

    private final CloudSimPlus simulation;
    private Datacenter datacenter;
    private Process pythonServerProcess;

    private static final class TeeOutputStream extends OutputStream {
        private final OutputStream out1;
        private final OutputStream out2;

        TeeOutputStream(OutputStream out1, OutputStream out2) {
            this.out1 = out1;
            this.out2 = out2;
        }

        @Override
        public void write(int b) throws java.io.IOException {
            out1.write(b);
            out2.write(b);
        }

        @Override
        public void write(byte[] b, int off, int len) throws java.io.IOException {
            out1.write(b, off, len);
            out2.write(b, off, len);
        }

        @Override
        public void flush() throws java.io.IOException {
            out1.flush();
            out2.flush();
        }
    }

    private static final class HostPlacementState {
        final long hostId;
        final int totalCores;
        final double cpuCapNorm;
        final double ramCapNorm;
        double currentCpuUtil = 0.0;
        double currentRamUtil = 0.0;
        int activeTaskCount = 0;
        boolean isActive = false;

        HostPlacementState(long hostId, int totalCores, double cpuCapNorm, double ramCapNorm) {
            this.hostId = hostId;
            this.totalCores = totalCores;
            this.cpuCapNorm = cpuCapNorm;
            this.ramCapNorm = ramCapNorm * PLACEMENT_RAM_SCALE;
        }

        double totalMipsCapacity() {
            return totalCores * PLACEMENT_CORE_MIPS;
        }
    }

    private static final class TraceTaskRecord {
        final String taskKey;
        final long jobId;
        final int taskIndex;
        final long cloudletId;
        final long originalMachineId;
        double startTimeSec = 0.0;
        double finishTimeSec = 7500.0;
        double cpuReqNorm = 0.001;
        double ramReqNorm = 0.001;
        double effectiveMips = -1.0;
        int schedulingClass = 0;
        int priority = 0;

        TraceTaskRecord(String taskKey, long jobId, int taskIndex, long originalMachineId) {
            this.taskKey = taskKey;
            this.jobId = jobId;
            this.taskIndex = taskIndex;
            this.originalMachineId = originalMachineId;
            long parsedId;
            try {
                parsedId = Long.parseLong(jobId + "" + taskIndex);
            } catch (NumberFormatException e) {
                parsedId = jobId * 1000L + taskIndex;
            }
            this.cloudletId = parsedId;
        }
    }

    private record RunningPlacement(double finishTimeSec, long hostId, double dCpu, double dRam) {}

    private static final class CustomStreamTaskReader extends GoogleTaskEventsTraceReader {
        CustomStreamTaskReader(
                CloudSimPlus simulation,
                String filePath,
                InputStream inputStream,
                java.util.function.Function<TaskEvent, Cloudlet> cloudletCreationFunction) {
            super(simulation, filePath, inputStream, cloudletCreationFunction);
        }
    }

    public static void main(String[] args) {
        PrintStream consoleOut = System.out;
        try {
            Path logPath = resolvePath("cloudsim_plus/GoogleSim_ML_log.txt", "../GoogleSim_ML_log.txt", "GoogleSim_ML_log.txt");
            PrintStream fileOut = new PrintStream(new FileOutputStream(logPath.toFile()), true, StandardCharsets.UTF_8);
            PrintStream tee = new PrintStream(new TeeOutputStream(consoleOut, fileOut), true, StandardCharsets.UTF_8);
            System.setOut(tee);
            System.setErr(fileOut);
        } catch (Exception e) {
            e.printStackTrace();
        }

        new GoogleSimML();
    }

    private static Path resolvePath(String fromRoot, String fromModule, String fallback) {
        if (Files.isDirectory(Paths.get("cloudsim_plus"))) {
            return Paths.get(fromRoot);
        }
        if (Files.isDirectory(Paths.get("..", "cloudsim-runner"))) {
            return Paths.get(fromModule);
        }
        return Paths.get(fallback);
    }

    private static Path resolveRepoRoot() {
        Path cwd = Paths.get("").toAbsolutePath();
        if (Files.isDirectory(cwd.resolve("energy_placement"))) {
            return cwd;
        }
        if (cwd.getParent() != null && Files.isDirectory(cwd.getParent().resolve("energy_placement"))) {
            return cwd.getParent();
        }
        if (cwd.getParent() != null && cwd.getParent().getParent() != null
                && Files.isDirectory(cwd.getParent().getParent().resolve("energy_placement"))) {
            return cwd.getParent().getParent();
        }
        return cwd;
    }

    public GoogleSimML() {
        try {
            loadPowerModelConfig();
            ensurePythonPlacementServerRunning();

            simulation = new CloudSimPlus();
            datacenter = createDatacenterFromTraceFile();

            final var taskReader = createMlPlacedTaskEventsReader(datacenter);
            final Collection<Cloudlet> createdCloudlets = taskReader.process();

            for (DatacenterBroker broker : taskReader.getBrokerManager().getBrokers()) {
                broker.setVmDestructionDelay(8000.0);
            }

            System.out.println("Beolvasott Hostok száma a Datacenterben: " + datacenter.getHostList().size());
            System.out.println("Beolvasott Cloudletek száma a Trace-ből: " + createdCloudlets.size());
            System.out.println("Szimuláció indítása (ML Energy-Aware Workload Placement / Megoldásunk)...");
            simulation.start();

            taskReader.getBrokerManager().getBrokers().stream().sorted().forEach(this::printCloudlets);
            printEnergyEvaluationAndComparison(datacenter, taskReader);
        } finally {
            stopPythonPlacementServerIfStarted();
        }
    }

    private void ensurePythonPlacementServerRunning() {
        HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
        if (isServerHealthy(client)) {
            System.out.println("[ML-BRIDGE] Python energy_placement REST szerver már fut: " + PLACEMENT_API_BASE);
            return;
        }

        Path repoRoot = resolveRepoRoot();
        Path pythonBin = repoRoot.resolve("data_extraction/.venv/bin/python");
        String pyCmd = Files.isExecutable(pythonBin) ? pythonBin.toString() : "python3";
        Path energyPlacementSrc = repoRoot.resolve("energy_placement/src");

        try {
            System.out.println("[ML-BRIDGE] Python energy_placement REST szerver indítása (" + PLACEMENT_API_BASE + ")...");
            ProcessBuilder pb = new ProcessBuilder(
                    pyCmd, "-m", "energy_placement.cli_server",
                    "serve", "--host", "127.0.0.1", "--port", "8765",
                    "--max-cpu", "0.25", "--max-ram", "0.25"
            );
            pb.directory(repoRoot.toFile());
            pb.environment().put("PYTHONPATH", energyPlacementSrc.toString());
            pb.redirectErrorStream(true);
            pythonServerProcess = pb.start();

            for (int attempt = 0; attempt < 50; attempt++) {
                Thread.sleep(200);
                if (isServerHealthy(client)) {
                    System.out.println("[ML-BRIDGE] Python energy_placement REST szerver sikeresen elindult.");
                    return;
                }
            }
            throw new IllegalStateException("A Python energy_placement REST szerver nem válaszolt időben.");
        } catch (Exception e) {
            throw new RuntimeException("Nem sikerült elindítani a Python energy_placement szervert: " + e.getMessage(), e);
        }
    }

    private boolean isServerHealthy(HttpClient client) {
        try {
            HttpRequest req = HttpRequest.newBuilder()
                    .uri(URI.create(PLACEMENT_API_BASE + "/health"))
                    .timeout(Duration.ofSeconds(1))
                    .GET()
                    .build();
            HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());
            return resp.statusCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }

    private void stopPythonPlacementServerIfStarted() {
        if (pythonServerProcess != null && pythonServerProcess.isAlive()) {
            pythonServerProcess.destroy();
        }
    }

    private void loadPowerModelConfig() {
        try {
            String content = readResourceOrFile(POWER_CONFIG_FILE);
            if (content == null) {
                System.out.println("[INFO] power_model_config.json nem található, beépített alapértelmezések használata.");
                return;
            }

            this.pIdle = parseJsonDouble(content, "p_idle", 100.0);
            this.pBusy = parseJsonDouble(content, "p_busy", 200.0);
            this.rParam = parseJsonDouble(content, "r_param", 1.4);
            this.alpha = parseJsonDouble(content, "alpha", 1.0);

            System.out.printf(Locale.US,
                    "[CONFIG] Energiamodell sikeresen betöltve: P_idle=%.1f W, P_busy=%.1f W, P_sleep=%.1f W, r=%.2f, alpha=%.4f%n",
                    pIdle, pBusy, pSleep, rParam, alpha);
        } catch (Exception e) {
            System.err.println("[FIGYELMEZTETÉS] Hiba a JSON olvasásakor: " + e.getMessage());
        }
    }

    private String readResourceOrFile(String resourcePath) throws Exception {
        try (InputStream is = getClass().getClassLoader().getResourceAsStream(resourcePath)) {
            if (is != null) {
                return new String(is.readAllBytes(), StandardCharsets.UTF_8);
            }
        }
        Path p = Paths.get(resourcePath);
        if (Files.exists(p)) {
            return Files.readString(p, StandardCharsets.UTF_8);
        }
        Path repoRoot = resolveRepoRoot();
        Path fromRepo = repoRoot.resolve("cloudsim_plus/cloudsim-runner/src/main/resources").resolve(resourcePath);
        if (Files.exists(fromRepo)) {
            return Files.readString(fromRepo, StandardCharsets.UTF_8);
        }
        return null;
    }

    private double parseJsonDouble(String json, String key, double defaultValue) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*([0-9.]+)").matcher(json);
        return m.find() ? Double.parseDouble(m.group(1)) : defaultValue;
    }

    private Long parseJsonLong(String json, String key) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*\"?([0-9]+)\"?").matcher(json);
        return m.find() ? Long.parseLong(m.group(1)) : null;
    }

    private Datacenter createDatacenterFromTraceFile() {
        final var placementPolicy = new VmPlacementPolicySimple();
        final var dc = new DatacenterSimple(simulation, placementPolicy) {
            @Override
            protected double updateCloudletProcessing() {
                double nextTime = super.updateCloudletProcessing();
                for (Host host : getHostList()) {
                    if (host.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                        pm.updateFromHost();
                    }
                }
                return nextTime;
            }
        };
        dc.setSchedulingInterval(1.0);

        final var reader = GoogleMachineEventsTraceReader.getInstance(MACHINE_EVENTS_FILE, this::createHost);
        reader.setMaxCpuCores(MAX_CORES);
        reader.setMaxRamCapacity(MAX_RAM);
        reader.setDatacenterForLaterHosts(dc);

        dc.addHostList(new ArrayList<>(reader.process()));
        return dc;
    }

    private Host createHost(final MachineEvent event) {
        final long cores = Math.max(1, event.getCpuCores());
        final long ram = Math.max(1024, event.getRam());
        final Host host = HostSimple.of(ram, HOST_BW, HOST_STORAGE, new CoreCapacity(cores, MIPS));
        host.setVmScheduler(new VmSchedulerTimeShared());
        host.setId(event.getMachineId());

        final var powerModel = new PowerModelGoogleNonLinearTst(pIdle, pBusy, rParam, alpha, pSleep);
        host.setPowerModel(powerModel);

        // Start all hosts in standby sleep state (30W); only hosts selected by ML placement wake up
        host.setActive(false);

        return host;
    }

    private GoogleTaskEventsTraceReader createMlPlacedTaskEventsReader(final Datacenter dc) {
        try {
            String remappedCsv = remapTasksViaPythonMlPlacement(dc);
            Path tempCsvPath = resolveRepoRoot().resolve("cloudsim_plus/cloudsim-runner/target/task-events-ml-placed.csv");
            Files.createDirectories(tempCsvPath.getParent());
            Files.writeString(tempCsvPath, remappedCsv, StandardCharsets.UTF_8);

            final var reader = new GoogleTaskEventsTraceReader(simulation, tempCsvPath.toString(), this::createCloudlet);
            reader.mapTasksToHosts(this::createVm);

            dc.getVmPlacementPolicy().setFindHostForVmFunction((VmPlacementPolicy policy, Vm vm) -> {
                Optional<Host> target = reader.findHostForVm(policy, vm);
                target.ifPresent(h -> {
                    if (!h.isActive()) {
                        h.setActive(true);
                    }
                });
                return target;
            });
            return reader;
        } catch (Exception e) {
            throw new RuntimeException("Nem sikerült létrehozni az ML trace readert: " + e.getMessage(), e);
        }
    }

    private String remapTasksViaPythonMlPlacement(final Datacenter dc) {
        try {
            String machineCsv = readResourceOrFile(MACHINE_EVENTS_FILE);
            String taskCsv = readResourceOrFile(TASK_EVENTS_FILE);
            if (machineCsv == null || taskCsv == null) {
                throw new IllegalStateException("A trace CSV fájlok nem találhatók.");
            }

            Map<Long, Double> cpuCapByHost = new HashMap<>();
            Map<Long, Double> ramCapByHost = new HashMap<>();
            try (BufferedReader br = new BufferedReader(new InputStreamReader(
                    new ByteArrayInputStream(machineCsv.getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (line.isBlank()) continue;
                    String[] parts = line.split(",");
                    long machineId = Long.parseLong(parts[1].trim());
                    double cpuCapNorm = Double.parseDouble(parts[4].trim());
                    double ramCapNorm = Double.parseDouble(parts[5].trim());
                    cpuCapByHost.put(machineId, cpuCapNorm);
                    ramCapByHost.put(machineId, ramCapNorm);
                }
            }

            Map<Long, HostPlacementState> hostStates = new LinkedHashMap<>();
            // Order hosts with 8-core, full-RAM machines first so waking a new host selects an 8-core host
            List<Host> orderedHosts = new ArrayList<>(dc.getHostList());
            orderedHosts.sort(Comparator.comparingLong((Host h) -> -h.getProcessor().getCores())
                    .thenComparingLong(h -> -h.getRam().getCapacity()));
            for (Host h : orderedHosts) {
                long machineId = h.getId();
                double cpuCap = cpuCapByHost.getOrDefault(machineId, 1.0);
                double ramCap = ramCapByHost.getOrDefault(machineId, 1.0);
                hostStates.put(machineId, new HostPlacementState(machineId, MAX_CORES, cpuCap, ramCap));
            }

            List<String[]> rawLines = new ArrayList<>();
            Map<String, TraceTaskRecord> tasksByKey = new LinkedHashMap<>();
            try (BufferedReader br = new BufferedReader(new InputStreamReader(
                    new ByteArrayInputStream(taskCsv.getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (line.isBlank()) continue;
                    String[] parts = line.split(",", -1);
                    rawLines.add(parts);

                    double tsSec = Double.parseDouble(parts[0].trim()) / 1_000_000.0;
                    long jobId = Long.parseLong(parts[2].trim());
                    int taskIdx = Integer.parseInt(parts[3].trim());
                    long origHostId = Long.parseLong(parts[4].trim());
                    int eventType = Integer.parseInt(parts[5].trim());
                    int schedClass = Integer.parseInt(parts[7].trim());
                    int priority = Integer.parseInt(parts[8].trim());
                    double cpuReq = Double.parseDouble(parts[9].trim());
                    double ramReq = Double.parseDouble(parts[10].trim());

                    String key = jobId + "_" + taskIdx;
                    TraceTaskRecord rec = tasksByKey.computeIfAbsent(
                            key, k -> new TraceTaskRecord(k, jobId, taskIdx, origHostId)
                    );
                    if (eventType == 0 || eventType == 1) {
                        rec.startTimeSec = tsSec;
                        rec.cpuReqNorm = cpuReq;
                        rec.ramReqNorm = ramReq;
                        rec.schedulingClass = schedClass;
                        rec.priority = priority;
                    } else if (eventType == 4) {
                        rec.finishTimeSec = tsSec;
                    }
                }
            }

            // Enrich task attributes from model_training/data/parsed_cloudlet_energy_dataset.csv if present
            Path enrichedCsv = resolveRepoRoot().resolve("model_training/data/parsed_cloudlet_energy_dataset.csv");
            if (Files.exists(enrichedCsv)) {
                List<String> lines = Files.readAllLines(enrichedCsv, StandardCharsets.UTF_8);
                for (int i = 1; i < lines.size(); i++) {
                    String row = lines.get(i);
                    if (row.isBlank()) continue;
                    String[] cols = row.split(",");
                    if (cols.length >= 30) {
                        long jobId = Long.parseLong(cols[1].trim());
                        int taskIdx = Integer.parseInt(cols[2].trim());
                        String key = jobId + "_" + taskIdx;
                        TraceTaskRecord rec = tasksByKey.get(key);
                        if (rec != null) {
                            rec.startTimeSec = Double.parseDouble(cols[14].trim());
                            rec.finishTimeSec = Double.parseDouble(cols[15].trim());
                            rec.cpuReqNorm = Double.parseDouble(cols[17].trim());
                            rec.ramReqNorm = Double.parseDouble(cols[18].trim());
                            rec.priority = Integer.parseInt(cols[25].trim());
                            rec.schedulingClass = Integer.parseInt(cols[26].trim());
                            rec.effectiveMips = Double.parseDouble(cols[29].trim());
                        }
                    }
                }
            }

            List<TraceTaskRecord> sortedTasks = new ArrayList<>(tasksByKey.values());
            sortedTasks.sort(Comparator.comparingDouble((TraceTaskRecord r) -> r.startTimeSec)
                    .thenComparingLong(r -> r.cloudletId));

            HttpClient httpClient = HttpClient.newBuilder()
                    .version(HttpClient.Version.HTTP_1_1)
                    .connectTimeout(Duration.ofSeconds(5))
                    .build();
            List<RunningPlacement> running = new ArrayList<>();
            Map<String, Long> assignedHostByTaskKey = new HashMap<>();

            for (TraceTaskRecord task : sortedTasks) {
                double tNow = task.startTimeSec;
                List<RunningPlacement> stillRunning = new ArrayList<>();
                for (RunningPlacement rp : running) {
                    if (rp.finishTimeSec() <= tNow) {
                        HostPlacementState hs = hostStates.get(rp.hostId());
                        if (hs != null) {
                            hs.currentCpuUtil = Math.max(0.0, hs.currentCpuUtil - rp.dCpu());
                            hs.currentRamUtil = Math.max(0.0, hs.currentRamUtil - rp.dRam());
                            hs.activeTaskCount = Math.max(0, hs.activeTaskCount - 1);
                            if (hs.activeTaskCount == 0) {
                                hs.isActive = false;
                            }
                        }
                    } else {
                        stillRunning.add(rp);
                    }
                }
                running = stillRunning;

                double effectiveMips = task.effectiveMips > 0.0
                        ? task.effectiveMips
                        : Math.max(1.0, task.cpuReqNorm * MAX_CORES * MIPS);
                double execTimeSec = Math.max(1.0, task.finishTimeSec - task.startTimeSec);

                String jsonPayload = buildPlaceRequestJson(task, effectiveMips, execTimeSec, hostStates.values());
                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create(PLACEMENT_API_BASE + "/place"))
                        .timeout(Duration.ofSeconds(5))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(jsonPayload, StandardCharsets.UTF_8))
                        .build();
                HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
                if (resp.statusCode() != 200) {
                    throw new IllegalStateException("HTTP " + resp.statusCode() + " from /place: " + resp.body());
                }

                Long selectedHostId = parseJsonLong(resp.body(), "selected_host_id");
                long chosenId = (selectedHostId != null && hostStates.containsKey(selectedHostId))
                        ? selectedHostId
                        : task.originalMachineId;

                HostPlacementState chosen = hostStates.get(chosenId);
                double dCpu = effectiveMips / chosen.totalMipsCapacity();
                double dRam = task.ramReqNorm / Math.max(0.05, chosen.ramCapNorm);
                chosen.currentCpuUtil += dCpu;
                chosen.currentRamUtil += dRam;
                chosen.activeTaskCount += 1;
                chosen.isActive = true;

                running.add(new RunningPlacement(task.finishTimeSec, chosenId, dCpu, dRam));
                assignedHostByTaskKey.put(task.taskKey, chosenId);
            }

            long uniqueSelectedHosts = assignedHostByTaskKey.values().stream().distinct().count();
            System.out.printf(Locale.US,
                    "[ML-BRIDGE] %d feladat sikeresen elhelyezve a Python ML motorral %d aktív hostra (%d host alvó állapotban marad).%n",
                    sortedTasks.size(), uniqueSelectedHosts, hostStates.size() - uniqueSelectedHosts);

            StringBuilder outCsv = new StringBuilder(taskCsv.length());
            for (String[] parts : rawLines) {
                String key = parts[2].trim() + "_" + parts[3].trim();
                Long newHostId = assignedHostByTaskKey.get(key);
                if (newHostId != null) {
                    parts[4] = String.valueOf(newHostId);
                }
                outCsv.append(String.join(",", parts)).append("\n");
            }
            return outCsv.toString();
        } catch (Exception e) {
            throw new RuntimeException("Hiba az ML feladat-elhelyezés során: " + e.getMessage(), e);
        }
    }

    private String buildPlaceRequestJson(
            TraceTaskRecord task,
            double effectiveMips,
            double execTimeSec,
            Collection<HostPlacementState> hosts) {
        StringBuilder sb = new StringBuilder(16384);
        sb.append("{\"task\":{");
        sb.append("\"task_id\":").append(task.cloudletId).append(',');
        sb.append("\"cpu_request_norm\":").append(task.cpuReqNorm).append(',');
        sb.append("\"ram_request_norm\":").append(task.ramReqNorm).append(',');
        sb.append("\"requested_mips\":").append(effectiveMips).append(',');
        sb.append("\"expected_duration_sec\":").append(execTimeSec).append(',');
        sb.append("\"priority\":").append(task.priority).append(',');
        sb.append("\"scheduling_class\":").append(task.schedulingClass).append(',');
        sb.append("\"submit_time_sec\":").append(task.startTimeSec);
        sb.append("},\"candidate_hosts\":[");

        boolean first = true;
        for (HostPlacementState h : hosts) {
            if (!first) sb.append(',');
            first = false;
            sb.append('{');
            sb.append("\"host_id\":").append(h.hostId).append(',');
            sb.append("\"total_cores\":").append(h.totalCores).append(',');
            sb.append("\"core_mips\":").append(PLACEMENT_CORE_MIPS).append(',');
            sb.append("\"total_ram_mb\":").append(MAX_RAM * PLACEMENT_RAM_SCALE).append(',');
            sb.append("\"cpu_capacity_norm\":").append(h.cpuCapNorm).append(',');
            sb.append("\"ram_capacity_norm\":").append(h.ramCapNorm).append(',');
            sb.append("\"current_cpu_util\":").append(h.currentCpuUtil).append(',');
            sb.append("\"current_ram_util\":").append(h.currentRamUtil).append(',');
            sb.append("\"is_active\":").append(h.isActive).append(',');
            sb.append("\"active_task_count\":").append(h.activeTaskCount).append(',');
            sb.append("\"power_profile\":{");
            sb.append("\"p_idle_watts\":").append(pIdle).append(',');
            sb.append("\"p_busy_watts\":").append(pBusy).append(',');
            sb.append("\"r_exponent\":").append(rParam).append(',');
            sb.append("\"alpha_pue\":").append(alpha).append(',');
            sb.append("\"p_sleep_watts\":").append(pSleep);
            sb.append("}}");
        }
        sb.append("]}");
        return sb.toString();
    }

    private Vm createVm(final TaskVmRequest request) {
        Host targetHost = datacenter.getHostById(request.machineId());
        long hostCores = (targetHost != null && targetHost != Host.NULL) ? targetHost.getProcessor().getCores() : MAX_CORES;
        long hostRam = (targetHost != null && targetHost != Host.NULL) ? targetHost.getRam().getCapacity() : MAX_RAM;

        Vm vm = VmSimple.of(new CoreCapacity(hostCores, MIPS)).setRam(hostRam).setBw(VM_BW).setSize(VM_SIZE);
        vm.setCloudletScheduler(new CloudletSchedulerTimeShared() {
            @Override
            public double getAvailableMipsByCore() {
                return getCurrentMipsShare().mips();
            }
        });
        return vm;
    }

    private Cloudlet createCloudlet(final TaskEvent event) {
        final long cores = 1;
        final double requestedMips = Math.max(1.0, event.getResourceRequestForCpuCores() * MAX_CORES * MIPS);
        return CloudletSimple.of(CLOUDLET_LENGTH, cores)
                .setFileSize(CLOUDLET_FILE_SIZE)
                .setOutputSize(CLOUDLET_FILE_SIZE)
                .setUtilizationModelCpu(new UtilizationModelDynamic(UtilizationModel.Unit.ABSOLUTE, requestedMips, requestedMips))
                .setUtilizationModelBw(new UtilizationModelDynamic(0.01))
                .setUtilizationModelRam(new UtilizationModelDynamic(0, 0));
    }

    private void printCloudlets(final DatacenterBroker broker) {
        final Collection<Cloudlet> finished = broker.getCloudletFinishedList();
        final var cloudlets = finished.stream().sorted(Comparator.comparingLong(Cloudlet::getId)).toList();
        new CloudletsTableBuilder(cloudlets)
                .addColumn(new TextTableColumn("Job", "ID"), Cloudlet::getJobId, 0)
                .setTitle("Simulation results for " + broker.getName() + " (Total finished: " + cloudlets.size() + ")")
                .build();
    }

    private void printEnergyEvaluationAndComparison(Datacenter dc, GoogleTaskEventsTraceReader taskReader) {
        long totalFinished = taskReader.getBrokerManager().getBrokers().stream()
                .mapToLong(b -> b.getCloudletFinishedList().size())
                .sum();
        long totalSuccess = taskReader.getBrokerManager().getBrokers().stream()
                .flatMap(b -> b.getCloudletFinishedList().stream())
                .filter(c -> c.getStatus() == Cloudlet.Status.SUCCESS)
                .count();

        System.out.println("\n==========================================================================================");
        System.out.println("   ML ENERGY-AWARE WORKLOAD PLACEMENT ENERGIA- ÉS TERHELÉSKIÉRTÉKELÉS (CLOUDSIM PLUS)     ");
        System.out.println("==========================================================================================");
        double totalActiveJoules = 0.0;
        double totalSleepJoules = 0.0;
        double totalStaticActiveIdleJoules = 0.0;
        double totalDynamicJoules = 0.0;
        double totalLinearJoules = 0.0;
        int activeHostCount = 0;
        int sleepingHostCount = 0;

        for (Host host : dc.getHostList()) {
            double hostActiveJoules = 0.0;
            double hostSleepJoules = 0.0;
            double hostLinearJoules = 0.0;
            double avgUtil = 0.0;
            double maxUtil = 0.0;
            boolean wasUsed = false;

            if (host.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                hostActiveJoules = pm.getTotalEnergyConsumed();
                hostSleepJoules = pm.getTotalSleepEnergyConsumed();
                hostLinearJoules = pm.getTotalLinearEnergyConsumed();
                totalStaticActiveIdleJoules += pm.getTotalStaticActiveIdleEnergyConsumed();
                totalDynamicJoules += pm.getTotalDynamicEnergyConsumed();
                avgUtil = pm.getAverageActiveUtilization();
                maxUtil = pm.getMaxUtilization();
                wasUsed = pm.getActiveTimeSeconds() > 0.0;
            }

            totalActiveJoules += hostActiveJoules;
            totalSleepJoules += hostSleepJoules;
            totalLinearJoules += hostLinearJoules;
            if (wasUsed) {
                activeHostCount++;
            } else {
                sleepingHostCount++;
            }

            double hostTotalWithSleepJoules = hostActiveJoules + hostSleepJoules;
            System.out.printf(Locale.US,
                    "Host %12d | Magok: %d | Állapot: %-6s | Átl/Max CPU: %5.2f%% / %5.2f%% | Nem-lin: %,12.2f J (%.4f kWh) | Lin: %,12.2f J%n",
                    host.getId(),
                    host.getProcessor().getCores(),
                    (wasUsed ? "AKTÍV" : "ALVÓ"),
                    avgUtil * 100.0,
                    maxUtil * 100.0,
                    hostTotalWithSleepJoules,
                    hostTotalWithSleepJoules / 3_600_000.0,
                    hostLinearJoules);
        }

        double totalWithSleepJoules = totalActiveJoules + totalSleepJoules;
        double totalStaticWithSleepJoules = totalStaticActiveIdleJoules + totalSleepJoules;

        // Baseline numbers from GoogleSim_log.txt (100 active hosts @ P_idle=100W)
        double baselineTotalJoules = 450_185_123.65;
        double baselineStaticIdleJoules = 447_732_459.24;
        double baselineDynamicJoules = 2_452_664.41;

        double staticSavingsPct = (1.0 - (totalStaticWithSleepJoules / baselineStaticIdleJoules)) * 100.0;
        double dynamicSavingsPct = (1.0 - (totalDynamicJoules / baselineDynamicJoules)) * 100.0;
        double totalSavingsPct = (1.0 - (totalWithSleepJoules / baselineTotalJoules)) * 100.0;

        System.out.println("------------------------------------------------------------------------------------------");
        System.out.printf(Locale.US, "Lefutott Cloudletek (SUCCESS / Összes): %d / %d db%n", totalSuccess, totalFinished);
        System.out.printf(Locale.US, "Aktív / Alvó / Összes Host: %d / %d / %d db%n",
                activeHostCount, sleepingHostCount, dc.getHostList().size());
        System.out.printf(Locale.US, "Aktív Hostok Statikus Idle (100W):      %.4f kWh (%,.2f Joules)%n",
                totalStaticActiveIdleJoules / 3_600_000.0, totalStaticActiveIdleJoules);
        System.out.printf(Locale.US, "Alvó Hostok Standby (30W):              %.4f kWh (%,.2f Joules)%n",
                totalSleepJoules / 3_600_000.0, totalSleepJoules);
        System.out.printf(Locale.US, "Dinamikus Feladat Energia:              %.4f kWh (%,.2f Joules)%n",
                totalDynamicJoules / 3_600_000.0, totalDynamicJoules);
        System.out.printf(Locale.US, "Teljes fogyasztás (30W Standby Sleep):  %.4f kWh (%,.2f Joules)%n",
                totalWithSleepJoules / 3_600_000.0, totalWithSleepJoules);
        StringBuilder comp = new StringBuilder();
        comp.append("==========================================================================================\n");
        comp.append("   ÖSSZEHASONLÍTÁS: BASELINE vs. ML PLACEMENT       \n");
        comp.append("==========================================================================================\n");
        comp.append(String.format(Locale.US, "%-36s | %-22s | %-22s | %-10s%n",
                "Metrika", "Baseline (GoogleSim)", "ML Placement (Miénk)", "Megtakarítás"));
        comp.append("------------------------------------------------------------------------------------------\n");
        comp.append(String.format(Locale.US, "%-36s | %-22s | %-22s | %-10s%n",
                "Aktív / Alvó Hostok",
                "100 aktív / 0 alvó",
                activeHostCount + " aktív / " + sleepingHostCount + " alvó",
                "-" + sleepingHostCount + " aktív host"));
        comp.append(String.format(Locale.US, "%-36s | %18.4f kWh | %18.4f kWh | %+9.2f%%%n",
                "Statikus + Alvó Energia (100W/30W)",
                baselineStaticIdleJoules / 3_600_000.0,
                totalStaticWithSleepJoules / 3_600_000.0,
                -staticSavingsPct));
        comp.append(String.format(Locale.US, "%-36s | %18.4f kWh | %18.4f kWh | %+9.2f%%%n",
                "Dinamikus Feladat Energia",
                baselineDynamicJoules / 3_600_000.0,
                totalDynamicJoules / 3_600_000.0,
                -dynamicSavingsPct));
        comp.append(String.format(Locale.US, "%-36s | %18.4f kWh | %18.4f kWh | %+9.2f%%%n",
                "Teljes Adatközponti Energia",
                baselineTotalJoules / 3_600_000.0,
                totalWithSleepJoules / 3_600_000.0,
                -totalSavingsPct));
        comp.append("==========================================================================================\n");

        System.out.print(comp);

        try {
            Path compPath = resolvePath(
                    "cloudsim_plus/GoogleSim_Comparison.txt",
                    "../GoogleSim_Comparison.txt",
                    "GoogleSim_Comparison.txt"
            );
            Files.writeString(compPath, comp.toString(), StandardCharsets.UTF_8);
        } catch (Exception e) {
            System.err.println("Hiba az összehasonlító fájl mentésekor: " + e.getMessage());
        }
    }
}
