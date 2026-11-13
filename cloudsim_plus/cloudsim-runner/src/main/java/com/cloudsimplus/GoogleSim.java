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
import org.cloudsimplus.schedulers.vm.VmSchedulerTimeShared;
import org.cloudsimplus.traces.google.GoogleMachineEventsTraceReader;
import org.cloudsimplus.traces.google.GoogleTaskEventsTraceReader;
import org.cloudsimplus.traces.google.MachineEvent;
import org.cloudsimplus.traces.google.TaskEvent;
import org.cloudsimplus.traces.google.TaskVmRequest;
import org.cloudsimplus.utilizationmodels.UtilizationModelDynamic;
import org.cloudsimplus.utilizationmodels.UtilizationModelFull;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;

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
    private static final long VM_SIZE = 10000;
    //private static final int CLOUDLET_LENGTH = 50_000;
    private static final long CLOUDLET_FILE_SIZE = 1024;

    private double pIdle = 100.0;
    private double pBusy = 200.0;
    private double rParam = 1.4;
    private double alpha = 1.0;

    private final CloudSimPlus simulation;

    public static void main(String[] args) {
        try {
            java.io.PrintStream fileOut = new java.io.PrintStream(new java.io.FileOutputStream("GoogleSim_log.txt"));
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
        taskReader.process();

        // A brókerek ne állítsák le a VM-eket, amíg minden késleltetett Cloudlet le nem futott:
        for (DatacenterBroker broker : taskReader.getBrokerManager().getBrokers()) {
            broker.setVmDestructionDelay(8000.0);
        }

        System.out.println("Beolvasott Hostok száma a Datacenterben: " + datacenter.getHostList().size());
        System.out.println("Szimuláció indítása...");
        simulation.start();

        taskReader.getBrokerManager().getBrokers().stream().sorted().forEach(this::printCloudlets);
        printEnergyEvaluation(datacenter);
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
        final var placementPolicy = new NonLinearEnergyAwarePlacementPolicy();
        final var datacenter = new DatacenterSimple(simulation, placementPolicy) {
            @Override
            protected double updateCloudletProcessing() {
                // Minden futó vagy várakozó Cloudlet végtelen (-10000) hosszát átállítjuk 10_000 MI-re,
                // hogy 10 másodperc alatt garantáltan befejeződjenek (SUCCESS):
                for (Host host : getHostList()) {
                    for (Vm vm : host.getVmList()) {
                        vm.getCloudletScheduler().getCloudletExecList().forEach(ce -> {
                            if (ce.getCloudlet().getLength() <= 0) {
                                ce.getCloudlet().setLength(10_000);
                            }
                        });
                    }
                }
                return super.updateCloudletProcessing();
            }
        };
        datacenter.setSchedulingInterval(10.0);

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

        // Minden szerver alvó állapotban indul, csak a heurisztika ébreszti fel a szükségeseket:
        host.setActive(false);

        return host;
    }

    private GoogleTaskEventsTraceReader createTaskEventsReader(final Datacenter datacenter) {
        return GoogleTaskEventsTraceReader
                .getInstance(simulation, TASK_EVENTS_FILE, this::createCloudlet)
                .mapTasksToHosts(this::createVm);
    }

    private Vm createVm(final TaskVmRequest request) {
        final long cores = Math.max(1, (long) Math.ceil(request.peakCpuCores() * MAX_CORES));
        final long ram = Math.max(1024, (long) Math.ceil(request.peakRam() * MAX_RAM));
        Vm vm = VmSimple.of(new CoreCapacity(cores, MIPS)).setRam(ram).setBw(VM_BW).setSize(VM_SIZE);
        vm.setCloudletScheduler(new org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerTimeShared());
        return vm;
    }
    
    private Cloudlet createCloudlet(final TaskEvent event) {
        final long cores = Math.max(1, event.actualCpuCores(MAX_CORES));
        Cloudlet cloudlet = new CloudletSimple(10_000, cores) {
            @Override
            public long getLength() {
                long len = super.getLength();
                return len > 0 ? len : 10_000;
            }

            @Override
            public long getTotalLength() {
                long total = super.getTotalLength();
                return total > 0 ? total : 10_000 * cores;
            }
        };

        return cloudlet
                .setFileSize(CLOUDLET_FILE_SIZE)
                .setOutputSize(CLOUDLET_FILE_SIZE)
                .setUtilizationModelCpu(new UtilizationModelFull())
                .setUtilizationModelBw(new UtilizationModelDynamic(0.1))
                .setUtilizationModelRam(new UtilizationModelDynamic(0.1));
    }

    private void printCloudlets(final DatacenterBroker broker) {
        final Collection<Cloudlet> finished = broker.getCloudletFinishedList();
        final var cloudlets = finished.stream().sorted(Comparator.comparingLong(Cloudlet::getId)).toList();
        new CloudletsTableBuilder(cloudlets)
                .addColumn(new TextTableColumn("Job", "ID"), Cloudlet::getJobId, 0)
                .setTitle("Simulation results for " + broker.getName())
                .build();
    }

    private void printEnergyEvaluation(Datacenter datacenter) {
        System.out.println("\n==========================================================================");
        System.out.println("       NEM-LINEÁRIS ENERGIATUDATOS KIÉRTÉKELÉS (FAN ET AL. MODELL)       ");
        System.out.println("==========================================================================");
        double totalDatacenterJoules = 0.0;
        int activeHostCount = 0;

        for (Host host : datacenter.getHostList()) {
            double hostJoules = 0.0;
            if (host.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                hostJoules = pm.getTotalEnergyConsumed();
            }

            totalDatacenterJoules += hostJoules;
            boolean wasUsed = hostJoules > 0.0;
            if (wasUsed) activeHostCount++;

            System.out.printf("Host %12d | Magok: %d | Állapot: %-8s | Fogyasztás: %,12.2f Joules (%.4f kWh)%n",
                    host.getId(),
                    MAX_CORES,
                    (wasUsed ? "AKTÍV" : "ALVÓ"),
                    hostJoules,
                    hostJoules / 3_600_000.0);
        }

        System.out.println("--------------------------------------------------------------------------");
        System.out.printf("Aktív / Összes Host: %d / %d db%n", activeHostCount, datacenter.getHostList().size());
        System.out.printf("Adatközpont teljes fogyasztása: %.4f kWh (%,.2f Joules)%n",
                totalDatacenterJoules / 3_600_000.0, totalDatacenterJoules);
        System.out.println("==========================================================================\n");
    }

    private static class NonLinearEnergyAwarePlacementPolicy extends VmPlacementPolicySimple {

        @Override
        public Optional<Host> defaultFindHostForVm(Vm vm) {
            List<Host> hostList = getDatacenter().getHostList();

            // Minden gép (az alvók is!) frissíti az óráját az aktuális szimulációs időre
            for (Host h : hostList) {
                if (h.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                    pm.updateFromHost();
                }
            }

            // 1. Sűrítés: Keresünk egy MÁR AKTÍV hostot, amire ráfér a VM
            Host bestActiveHost = hostList.stream()
                    .filter(Host::isActive)
                    .filter(h -> h.isSuitableForVm(vm))
                    .max(Comparator.comparingInt(h -> h.getVmList().size()))
                    .orElse(null);

            if (bestActiveHost != null) {
                if (bestActiveHost.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                    pm.updateFromHost();
                }
                return Optional.of(bestActiveHost);
            }

            // 2. Ébresztés: Ha egyik aktív gép sem bírja el, felébresztünk egy alvó gépet
            for (Host host : hostList) {
                if (!host.isActive() && host.isSuitableForVm(vm)) {
                    host.setActive(true);
                    if (host.getPowerModel() instanceof PowerModelGoogleNonLinearTst pm) {
                        pm.updateFromHost();
                    }
                    System.out.printf("[HEURISZTIKA] Host %d felébresztve a(z) VM %d számára (t=%.1f s)!%n",
                            host.getId(), vm.getId(), getDatacenter().getSimulation().clock());
                    return Optional.of(host);
                }
            }

            return Optional.empty();
        }
    }
}