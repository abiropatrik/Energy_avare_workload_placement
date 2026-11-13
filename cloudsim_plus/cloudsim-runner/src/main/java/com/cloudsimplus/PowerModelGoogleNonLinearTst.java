package com.cloudsimplus;

import org.cloudsimplus.power.models.PowerModelHostSimple;

public class PowerModelGoogleNonLinearTst extends PowerModelHostSimple {
    private final double pIdle;
    private final double pBusy;
    private final double r;
    private final double alpha;

    private double totalEnergyJoules = 0.0;
    private double lastClock = 0.0;
    private double lastPower = 0.0;

    public PowerModelGoogleNonLinearTst(double pIdle, double pBusy, double r, double alpha) {
        super(pBusy * alpha, pIdle * alpha);
        this.pIdle = pIdle;
        this.pBusy = pBusy;
        this.r = r;
        this.alpha = alpha;
    }

    @Override
    public double getPowerInternal(double utilization) throws IllegalArgumentException {
        if (getHost() != null && !getHost().isActive()) {
            trackEnergy(0.0);
            return 0.0;
        }

        double u = Math.min(1.0, Math.max(0.0, utilization));

        double power;
        if (u <= 0.0) {
            power = pIdle * alpha;
        } else if (u >= 1.0) {
            power = pBusy * alpha;
        } else {
            double nonLinearFactor = (2.0 * u) - Math.pow(u, r);
            power = (pIdle + (pBusy - pIdle) * nonLinearFactor) * alpha;
        }

        trackEnergy(power);
        return power;
    }

    public void updateFromHost() {
        if (getHost() != null) {
            // Ha nincs közvetlen metrika, a futó VM-ek arányából becsüljük a kihasználtságot
            double u = getHost().getCpuPercentUtilization();
            if (u <= 0.0 && !getHost().getVmList().isEmpty()) {
                u = Math.min(1.0, getHost().getVmList().size() * 0.25);
            }
            getPowerInternal(u);
        }
    }

    private void trackEnergy(double currentPower) {
        if (getHost() != null && getHost().getSimulation() != null) {
            double currentClock = getHost().getSimulation().clock();
            double timeDiff = currentClock - lastClock;
            if (timeDiff > 0) {
                totalEnergyJoules += lastPower * timeDiff;
                lastClock = currentClock;
            }
        }
        lastPower = currentPower;
    }

    public double getTotalEnergyConsumed() {
        updateFromHost();
        return totalEnergyJoules;
    }
}