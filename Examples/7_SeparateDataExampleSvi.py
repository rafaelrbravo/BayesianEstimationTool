import numpyro as npo
npo.set_host_device_count(4)

import jax.numpy as jnp
import numpyro.distributions as dist
from jax import random

import BayesianEstimationTool as bet


# ---------------------------------------------------------------------
# Generate 10 synthetic patient trajectories
# ---------------------------------------------------------------------

keyG,keyNoise=random.split(random.PRNGKey(2),2)

nPatients=10
nTimes=8
times=jnp.linspace(0,10,nTimes)

# True population:
# mean growth rate = 0.15
# std growth rate  = 0.03

trueG=0.15+0.03*random.normal(keyG,(nPatients,))

# Give patients slightly different initial tumor sizes.

v0=jnp.linspace(0.8,1.2,nPatients)
trueTumorSize=v0[:,None]*jnp.exp(trueG[:,None]*times)
tumorSize=trueTumorSize+0.05*random.normal(keyNoise,trueTumorSize.shape)

data={
    "times":jnp.tile(times,(nPatients,1)),
    "v0":v0,
    "tumorSize":tumorSize,
}


# ---------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------

# Analytical solution of dV/dt = gV.

# localZs["g"] is the standardized patient-specific deviation.
# Convert it to the physical growth rate using the population mean/std.

def ModelFn(globalParams,localZs,data):
    g=globalParams["gMean"]+globalParams["gStd"]*localZs["g"]
    return {"tumorSize":data["v0"]*jnp.exp(g*data["times"])}


# Population parameters and observation noise.

def GlobalPriorFn(dataShapes):
    return {
        "gMean":dist.Normal(0.15,0.1),
        "gStd":dist.HalfNormal(0.1),
        "sigma":dist.HalfNormal(0.1),
    }


# Training likelihood for one patient; BET vectorizes it across patients.

def TrainLikelihoodFn(globalParams,localZs,data,modelOut):
    return {"tumorSize":(data["tumorSize"],dist.Normal(modelOut["tumorSize"],globalParams["sigma"]))}


# Estimate likelihood for one patient; only the first nFit observations are used.

def EstimateLikelihoodFn(globalParams,localZs,data,modelOut):
    nFit=3
    tumorSize=modelOut["tumorSize"]
    mask=jnp.arange(tumorSize.shape[-1])<nFit
    return {"tumorSize":(data["tumorSize"],dist.Normal(tumorSize,globalParams["sigma"]).mask(mask))}


# Score only the last five observations; the first three may be used for fitting.

def ScoreFn(modelOut,data):
    return jnp.mean(jnp.abs(modelOut["tumorSize"][3:]-data["tumorSize"][3:]))


# ---------------------------------------------------------------------
# Construct Estimator
# ---------------------------------------------------------------------

trainData={k:v[:5] for k,v in data.items()}
testData={k:v[5:] for k,v in data.items()}

est=bet.Estimator(data=trainData,ModelFn=ModelFn,localZNames=["g"],GlobalPriorFn=GlobalPriorFn,rngSeed=0)

# Patients 0-4 train the population model.
# Patients 5-9 are completely held out.


# ---------------------------------------------------------------------
# 1. TRAINING
#
# Infer:
# - population mean of g
# - population std of g
# - g for each training patient
# - observation noise sigma
#
# using all observations from the five training patients.
# ---------------------------------------------------------------------

# This simple model fits quickly, so progressBar=False avoids NumPyro's
# loss-history overhead. Keep the default True for longer-running models.
est.Train( TrainLikelihoodFn=TrainLikelihoodFn, Method=bet.Svi(numSteps=10000,numSamples=2000,stepSize=0.01,progressBar=False), printSummary=True)
trainScores=est.ScoreTrainSamples(ScoreFn=ScoreFn)


# ---------------------------------------------------------------------
# 2. ESTIMATION WITHOUT INFERENCE
#
# Do not use any test-patient observations for inference.
#
# Use the median global posterior state to keep this introductory run fast.
# For each test patient, sample local Zs from the learned
# population distribution and generate trajectories.
#
# numSamples controls the number of local Z samples generated.
# ---------------------------------------------------------------------

est.Estimate( estimateData=testData, EstimateLikelihoodFn=None, nGlobalSamples=None, nLocalZSamples=2000)
noInferenceScores=est.ScoreEstimateSamples(ScoreFn=ScoreFn)


# ---------------------------------------------------------------------
# 3. ESTIMATION WITH SVI
#
# Use the median global parameter values from the training posterior
# and infer each test patient's local Z using early observations.
#
# EstimateLikelihoodFn exposes only the first nFit=3 tumor measurements,
# so each test patient's g is updated using its early trajectory.
#
# ScoreFn evaluates only the final five measurements, held out from inference.
# ---------------------------------------------------------------------

est.Estimate( estimateData=testData, EstimateLikelihoodFn=EstimateLikelihoodFn, Method=bet.Svi, nGlobalSamples=None, printSummary=True)
estimateSviScores=est.ScoreEstimateSamples(ScoreFn=ScoreFn)


# ---------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------

print("Training score:      ",jnp.mean(trainScores))
print("Estimate score, no inference: ",jnp.mean(noInferenceScores))
print("Estimate score, SVI:          ",jnp.mean(estimateSviScores))
