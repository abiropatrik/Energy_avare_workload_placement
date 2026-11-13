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

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;

public class GoogleSim {
    private static final String MACHINE_EVENTS_FILE = "workload/google-traces/machine-events-sample.csv";
    private static final String TASK_EVENTS_FILE = "workload/google-traces/task-events-sample.csv";
    private static final String POWER_CONFIG_FILE = "workload/google-traces/power_model_config.json";

    private static final int MAX_CORES = 8;
    private static final long MAX_RAM = 16384;        // 16 GB
    private static final long HOST_STORAGE = 1000000; // 1 TB
    private static final long HOST_BW = 10000;        // 10 Gbps
    private static final double MIPS = 1000;

    private static final long VM_BW = 100;
    private static final long VM_SIZE = 1000;
    private static final int CLOUDLET_LENGTH = -10_000;
    private static final long CLOUDLET_FILE_SIZE = 1024;

    private double pIdle = 100.0;
    private double pBusy = 200.0;
    private double rParam = 1.4;
    private double alpha = 1.0;

    private final CloudSimPlus simulation;

    public static void main(String[] args) {
        try {
            java.nio.file.Path logPath = Paths.get("cloudsim_plus", "GoogleSim_log.txt");
            if (!Files.isDirectory(Paths.get("cloudsim_plus"))) {
                if (Files.isDirectory(Paths.get("..", "cloudsim-runner"))) {
                    logPath = Paths.get("..", "GoogleSim_log.txt");
                } else {
                    logPath = Paths.get("GoogleSim_log.txt");
                }
            }
            java.io.PrintStream fileOut = new java.io.PrintStream(new java.io.FileOutputStream(logPath.toFile()));
            System.setOut(fileOut);
            System.setErr(fileOut);
        } catch (java.io.FileNotFoundException e) {
            e.printStackTrace();
        }

        new GoogleSim();
    }

    public GoogleSim() {
        loadPowerModelConfig();

        simulation = new CloudSimPlus();

        final Datacenter datacenter = createDatacenterFromTraceFile();
        final var taskReader = createTaskEventsReader(datacenter);
        final Collection<Cloudlet> createdCloudlets = taskReader.process();

        // Keep VMs alive across the entire 2-hour (7500s) trace window so delayed tasks can execute:
        for (DatacenterBroker broker : taskReader.getBrokerManager().getBrokers()) {
            broker.setVmDestructionDelay(8000.0);
        }

        System.out.println("Beolvasott Hostok száma a Datacenterben: " + datacenter.getHostList().size());
        System.out.println("Beolvasott Cloudletek száma a Trace-ből: " + createdCloudlets.size());
        System.out.println("Szimuláció indítása (Eredeti Google Trace elhelyezés / Baseline)...");
        simulation.start();

        taskReader.getBrokerManager().getBrokers().stream().sorted().forEach(this::printCloudlets);
        printEnergyEvaluation(datacenter, taskReader);
    }

    private void loadPowerModelConfig() {
        try {
            String content = null;
            try (InputStream is = getClass().getClassLoader().getResourceAsStream(POWER_CONFIG_FILE)) {
                if (is != null) {
                    content = new String(is.readAllBytes(), StandardCharsets.UTF_8);
                }
            }
            if (content == null && Files.exists(Paths.get(POWER_CONFIG_FILE))) {
                content = Files.readString(Paths.get(POWER_CONFIG_FILE));
            }

            if (content == null) {
                System.out.println("[INFO] power_model_config.json nem található, beépített alapértelmezések használata.");
                return;
            }

            this.pIdle = parseJsonDouble(content, "p_idle", 100.0);
            this.pBusy = parseJsonDouble(content, "p_busy", 200.0);
            this.rParam = parseJsonDouble(content, "r_param", 1.4);
            this.alpha = parseJsonDouble(content, "alpha", 1.0);

            System.out.printf("[CONFIG] Energiamodell sikeresen betöltve: P_idle=%.1f W, P_busy=%.1f W, r=%.2f, alpha=%.4f%n",
                    pIdle, pBusy, rParam, alpha);
        } catch (Exception e) {
            System.err.println("[FIGYELMEZTETÉS] Hiba a JSON olvasásakor: " + e.getMessage());
        }
    }

    private double parseJsonDouble(String json, String key, double defaultValue) {
        java.util.regex.Matcher m = java.util.regex.Pattern.compile("\"" + key + "\"\\s*:\\s*([0-9.]+)").matcher(json);
        return m.find() ? Double.parseDouble(m.group(1)) : defaultValue;
    }

    private Datacenter createDatacenterFromTraceFile() {
        final var placementPolicy = new VmPlacementPolicySimple();
        final var datacenter = new DatacenterSimple(simulation, placementPolicy) {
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
        datacenter.setSchedulingInterval(1.0);

        final var reader = GoogleMachineEventsTraceReader.getInstance(MACHINE_EVENTS_FILE, this::createHost);
        reader.setMaxCpuCores(MAX_CORES);
        reader.setMaxRamCapacity(MAX_RAM);
        reader.setDatacenterForLaterHosts(datacenter);

        datacenter.addHostList(new ArrayList<>(reader.process()));
        return datacenter;
    }

    private Host createHost(final MachineEvent event) {
        final long cores = Math.max(1, event.getCpuCores());
        final long ram = Math.max(1024, event.getRam());
        final Host host = HostSimple.of(ram, HOST_BW, HOST_STORAGE, new CoreCapacity(cores, MIPS));
        host.setVmScheduler(new VmSchedulerTimeShared());
        host.setId(event.getMachineId());

        final var powerModel = new PowerModelGoogleNonLinearTst(pIdle, pBusy, rParam, alpha);
        host.setPowerModel(powerModel);

        return host;
    }

    private GoogleTaskEventsTraceReader createTaskEventsReader(final Datacenter datacenter) {
        final var reader = GoogleTaskEventsTraceReader
                .getInstance(simulation, TASK_EVENTS_FILE, this::createCloudlet)
                .mapTasksToHosts(this::createVm);

        // Baseline: place VMs on the exact Host (machine_id) where they ran in the Google trace
        datacenter.getVmPlacementPolicy().setFindHostForVmFunction(reader::findHostForVm);
        return reader;
    }

    private Vm createVm(final TaskVmRequest request) {
        final long cores = Math.max(1, (long) Math.ceil(request.peakCpuCores() * MAX_CORES));
        final long ram = Math.max(512, (long) Math.ceil(request.peakRam() * MAX_RAM));
        Vm vm = VmSimple.of(new CoreCapacity(cores, MIPS)).setRam(ram).setBw(VM_BW).setSize(VM_SIZE);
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
                .setUtilizationModelRam(new UtilizationModelDynamic(0, event.getResourceRequestForRam()));
    }

    private void printCloudlets(final DatacenterBroker broker) {
        final Collection<Cloudlet> finished = broker.getCloudletFinishedList();
        final var cloudlets = finished.stream().sorted(Comparator.comparingLong(Cloudlet::getId)).toList();
        new CloudletsTableBuilder(cloudlets)
                .addColumn(new TextTableColumn("Job", "ID"), Cloudlet::getJobId, 0)
                .setTitle("Simulation results for " + broker.getName() + " (Total finished: " + cloudlets.size() + ")")
                .build();
    }

    private void printEnergyEvaluation(Datacenter datacenter, GoogleTaskEventsTraceReader taskReader) {
        long totalFinished = taskReader.getBrokerManager().getBrokers().stream()
                .mapToLong(b -> b.getCloudletFinishedList().size())
                .sum();
        long totalSuccess = taskReader.getBrokerManager().getBrokers().stream()
                .flatMap(b -> b.getCloudletFinishedList().stream())
                .filter(c -> c.getStatus() == Cloudlet.Status.SUCCESS)
                .count();

        System.out.println("\n==========================================================================================");
        System.out.println("   EREDETI GOOGLE TRACE (BASELINE) ENERGIA- ÉS TERHELÉSKIÉRTÉKELÉS (FAN ET AL. MODELL)   ");
        System.out.println("==========================================================================================");
        double totalDatacenterJoules = 0.0;
        double totalLinearJoules = 0.0;
        int activeHostCount = 0;

        for (Host host : datacenter.getHostList()) {
            double hostJoules = 0.0;
            double hostLinearJoules = 0.0;
            double avgUtil = 0.0;
            double maxUtil = 0.0;
            if (host.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                hostJoules = pm.getTotalEnergyConsumed();
                hostLinearJoules = pm.getTotalLinearEnergyConsumed();
                avgUtil = pm.getAverageActiveUtilization();
                maxUtil = pm.getMaxUtilization();
            }

            totalDatacenterJoules += hostJoules;
            totalLinearJoules += hostLinearJoules;
            boolean wasUsed = hostJoules > 0.0;
            if (wasUsed) activeHostCount++;

            System.out.printf("Host %12d | Magok: %d | Állapot: %-6s | Átl/Max CPU: %5.2f%% / %5.2f%% | Nem-lin: %,12.2f J (%.4f kWh) | Lin: %,12.2f J%n",
                    host.getId(),
                    MAX_CORES,
                    (wasUsed ? "AKTÍV" : "ALVÓ"),
                    avgUtil * 100.0,
                    maxUtil * 100.0,
                    hostJoules,
                    hostJoules / 3_600_000.0,
                    hostLinearJoules);
        }

        System.out.println("------------------------------------------------------------------------------------------");
        System.out.printf("Lefutott Cloudletek (SUCCESS / Összes): %d / %d db%n", totalSuccess, totalFinished);
        System.out.printf("Aktív / Összes Host: %d / %d db%n", activeHostCount, datacenter.getHostList().size());
        System.out.printf("Teljes fogyasztás (Nem-lineáris Fan et al.): %.4f kWh (%,.2f Joules)%n",
                totalDatacenterJoules / 3_600_000.0, totalDatacenterJoules);
        System.out.printf("Teljes fogyasztás (Lineáris alapmodell):     %.4f kWh (%,.2f Joules)%n",
                totalLinearJoules / 3_600_000.0, totalLinearJoules);
        System.out.println("==========================================================================================\n");
    }
}
