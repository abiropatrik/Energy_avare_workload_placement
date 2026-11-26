package com.cloudsimplus;

import org.cloudsimplus.power.models.PowerModelHostSimple;

public class PowerModelGoogleNonLinearTst extends PowerModelHostSimple {
    private final double pIdle;
    private final double pBusy;
    private final double r;
    private final double alpha;
    private final double pSleep;

    private double totalEnergyJoules = 0.0;
    private double totalLinearEnergyJoules = 0.0;
    private double totalSleepEnergyJoules = 0.0;
    private double lastClock = 0.0;
    private double lastPower = 0.0;
    private double lastLinearPower = 0.0;
    private double maxUtilization = 0.0;
    private double weightedUtilizationTime = 0.0;
    private double activeTimeSeconds = 0.0;
    private double sleepTimeSeconds = 0.0;
    private double lastUtilization = 0.0;
    private boolean lastActive = false;

    public PowerModelGoogleNonLinearTst(double pIdle, double pBusy, double r, double alpha) {
        this(pIdle, pBusy, r, alpha, 30.0);
    }

    public PowerModelGoogleNonLinearTst(double pIdle, double pBusy, double r, double alpha, double pSleep) {
        super(pBusy * alpha, pIdle * alpha);
        this.pIdle = pIdle;
        this.pBusy = pBusy;
        this.r = r;
        this.alpha = alpha;
        this.pSleep = pSleep;
    }

    public double evaluateSleepPower() {
        return pSleep * alpha;
    }

    public double evaluateNonLinearPower(double utilization) {
        double u = Math.min(1.0, Math.max(0.0, utilization));
        if (u <= 0.0) {
            return pIdle * alpha;
        } else if (u >= 1.0) {
            return pBusy * alpha;
        }
        double nonLinearFactor = (2.0 * u) - Math.pow(u, r);
        return (pIdle + (pBusy - pIdle) * nonLinearFactor) * alpha;
    }

    public double evaluateLinearPower(double utilization) {
        double u = Math.min(1.0, Math.max(0.0, utilization));
        return (pIdle + (pBusy - pIdle) * u) * alpha;
    }

    @Override
    public double getPowerInternal(double utilization) throws IllegalArgumentException {
        if (getHost() != null && !getHost().isActive()) {
            trackEnergy(0.0, 0.0, 0.0, false);
            return 0.0;
        }

        double u = Math.min(1.0, Math.max(0.0, utilization));
        double power = evaluateNonLinearPower(u);
        double linearPower = evaluateLinearPower(u);

        trackEnergy(power, linearPower, u, true);
        return power;
    }

    public void updateFromHost() {
        if (getHost() != null) {
            double u = getHost().getCpuPercentUtilization();
            getPowerInternal(u);
        }
    }

    private void trackEnergy(double currentPower, double currentLinearPower, double currentUtil, boolean currentlyActive) {
        if (getHost() != null && getHost().getSimulation() != null) {
            double currentClock = getHost().getSimulation().clock();
            double timeDiff = currentClock - lastClock;
            if (timeDiff > 0) {
                totalEnergyJoules += lastPower * timeDiff;
                totalLinearEnergyJoules += lastLinearPower * timeDiff;
                if (lastActive) {
                    activeTimeSeconds += timeDiff;
                    weightedUtilizationTime += lastUtilization * timeDiff;
                } else {
                    sleepTimeSeconds += timeDiff;
                    totalSleepEnergyJoules += evaluateSleepPower() * timeDiff;
                }
                lastClock = currentClock;
            }
        }
        if (currentlyActive && currentUtil > maxUtilization) {
            maxUtilization = currentUtil;
        }
        lastPower = currentPower;
        lastLinearPower = currentLinearPower;
        lastUtilization = currentUtil;
        lastActive = currentlyActive;
    }

    public double getTotalEnergyConsumed() {
        updateFromHost();
        return totalEnergyJoules;
    }

    public double getTotalLinearEnergyConsumed() {
        updateFromHost();
        return totalLinearEnergyJoules;
    }

    public double getTotalSleepEnergyConsumed() {
        updateFromHost();
        return totalSleepEnergyJoules;
    }

    public double getTotalEnergyWithSleepConsumed() {
        updateFromHost();
        return totalEnergyJoules + totalSleepEnergyJoules;
    }

    public double getTotalStaticActiveIdleEnergyConsumed() {
        updateFromHost();
        return (pIdle * alpha) * activeTimeSeconds;
    }

    public double getTotalDynamicEnergyConsumed() {
        updateFromHost();
        return Math.max(0.0, totalEnergyJoules - getTotalStaticActiveIdleEnergyConsumed());
    }

    public double getMaxUtilization() {
        return maxUtilization;
    }

    public double getAverageActiveUtilization() {
        return activeTimeSeconds > 0 ? weightedUtilizationTime / activeTimeSeconds : 0.0;
    }

    public double getActiveTimeSeconds() {
        return activeTimeSeconds;
    }

    public double getSleepTimeSeconds() {
        return sleepTimeSeconds;
    }
}
