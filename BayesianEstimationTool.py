import numpyro as npo
import numpyro.distributions as dist
from jax import random, vmap
import jax.numpy as jnp
from pprint import pprint
import jax
import gc
import functools
import numpy as np
import inspect
import os
import warnings
from pathlib import Path

class Estimator():
    _samplePrefixes=("__globalParam__","__localZ__","__cholesky__")
    _modelOutputPrefix="__modelOutput__"

    def __init__(self,data,ModelFn,localZNames=None,GlobalPriorFn=None,lkjConcentration=2.0,rngSeed=None):
        self._ValidateInit(data,ModelFn,localZNames,GlobalPriorFn,lkjConcentration,rngSeed)
        self._data=data
        self._localZNames=[] if localZNames is None else localZNames
        self._ModelFn=ModelFn
        self._GlobalPriorFn=GlobalPriorFn
        self._lkjConcentration=lkjConcentration
        self._modelFnName=self._GetFnName(self._ModelFn)
        self._globalPriorFnName=self._GetFnName(self._GlobalPriorFn)
        self._globalNames=None
        self._key=None if rngSeed is None else random.PRNGKey(rngSeed)
        self._ClearTrainState()
        self._ClearEstimateState()

    def Train(self,TrainLikelihoodFn,Method,trainDataIdxs=None,printSummary=False,rngSeed=None,saveLocalZs=True,saveModelOut=False):
        if trainDataIdxs is None: trainDataIdxs=np.arange(len(self._data[next(iter(self._data))]))
        Method=self._ResolveMethod(Method,estimate=False)
        self._ValidateTrain(trainDataIdxs,TrainLikelihoodFn,Method,printSummary,rngSeed,saveLocalZs,saveModelOut)
        self._SetTrainState(trainDataIdxs,TrainLikelihoodFn,Method)
        dataShapes={key:value.shape[1:] for key,value in self._data.items()}
        fitModel=functools.partial(self._RunMethodTrain,TrainLikelihoodFn,dataShapes,saveModelOut,**self._GetTrainData())
        samplePrefixes=self._samplePrefixes+(self._modelOutputPrefix,) if saveModelOut else self._samplePrefixes
        result=Method._Fit(fitModel,self._NextKey(rngSeed),samplePrefixes)
        post=result["samples"]
        self._trainGlobals=self._GetPost(post,"__globalParam__")
        self._trainCholesky=post.get("__cholesky__")
        if saveLocalZs: self._trainLocalZs=self._GetPost(post,"__localZ__")
        if saveModelOut: self._trainModelOut=self._GetPost(post,"__modelOutput__")
        self._ClearEstimateState()
        if printSummary: self._PrintMethodSummary(Method,result["output"],post,self._localZNames,self._globalNames,"--= Training posterior summary =--")
        jax.block_until_ready(post)
        self._ClearJAX()
        return result["output"]

    def Estimate(self,estimateData,EstimateLikelihoodFn=None,Method=None,nGlobalSamples=None,nLocalZSamples=2000,printSummary=False,rngSeed=None,saveModelOut=False):
        if isinstance(estimateData,dict): estimateData=self._NormalizeEstimateData(estimateData)
        if EstimateLikelihoodFn is not None: Method=self._ResolveMethod(Method,estimate=True)
        self._ValidateEstimate(estimateData,EstimateLikelihoodFn,Method,nGlobalSamples,nLocalZSamples,printSummary,rngSeed,saveModelOut)
        self._SetEstimateState(estimateData,EstimateLikelihoodFn,Method,nGlobalSamples,nLocalZSamples)
        if EstimateLikelihoodFn is None:
            result=self._EstimateNoEstimator(nGlobalSamples,nLocalZSamples,rngSeed,saveModelOut)
        else:
            fitResults=self._EstimateMethod(EstimateLikelihoodFn,Method,nGlobalSamples,rngSeed,saveModelOut)
            if printSummary:
                for i,fitResult in enumerate(fitResults):
                    title="--= Estimation posterior summary =--" if len(fitResults)==1 else f"--= Estimation posterior summary {i+1} =--"
                    if self._estimateGlobals:
                        print(title)
                        print("Global parameter values:")
                        for name,value in self._estimateGlobals.items(): print(f"  {name}: {np.asarray(value[i])}")
                        title=None
                    self._PrintMethodSummary(Method,fitResult["output"],fitResult["samples"],self._localZNames,[],title)
            result=[fitResult["output"] for fitResult in fitResults]
        return result

    def ScoreTrainSamples(self,ScoreFn,nSamples=None,rngSeed=None):
        self._ValidateScoreTrainSamples(ScoreFn,nSamples,rngSeed)
        nPost=self._GetNTrainSamples()
        if nSamples is None: idxs=jnp.arange(nPost)
        else: idxs=self._GetRandomIndices( nSamples, nPost, self._NextKey(rngSeed))
        data=self._GetTrainData()
        if self._trainModelOut is not None: modelOut={ name:value[idxs] for name,value in self._trainModelOut.items() }
        else:
            globalParams={ name:value[idxs] for name,value in self._trainGlobals.items() }
            if self._localZNames:
                localZs={ name:value[idxs] for name,value in self._trainLocalZs.items() }
                modelOut=vmap( vmap(self._ModelFn,in_axes=(None,0,0)), in_axes=(0,0,None))(globalParams,localZs,data)
            else: modelOut=vmap( vmap(self._ModelFn,in_axes=(None,None,0)), in_axes=(0,None,None))(globalParams,{},data)
        return vmap( vmap(ScoreFn,in_axes=(0,0)), in_axes=(0,None))(modelOut,data)

    def ScoreEstimateSamples(self,ScoreFn,nSamples=None,rngSeed=None):
        self._ValidateScoreEstimateSamples(ScoreFn,nSamples,rngSeed)
        if self._estimateModelOut is not None: nLocal=next(iter(self._estimateModelOut.values())).shape[1]
        else: nLocal=next(iter(self._estimateLocalZs.values())).shape[1]
        if nSamples is None: idxs=jnp.arange(nLocal)
        else: idxs=self._GetRandomIndices( nSamples, nLocal, self._NextKey(rngSeed))
        data=self._GetEstimateData()
        if self._estimateModelOut is not None: modelOut={ name:value[:,idxs] for name,value in self._estimateModelOut.items() }
        else:
            localZs={ name:value[:,idxs] for name,value in self._estimateLocalZs.items() }
            modelOut=self._RunModelSamples( self._estimateGlobals, localZs, data)
        return vmap( vmap( vmap(ScoreFn,in_axes=(0,0)), in_axes=(0,None)), in_axes=(0,None))(modelOut,data)

    def Save( self, fileName, saveTrainLocalZs=True, saveEstimateLocalZs=True, saveTrainModelOut=False, saveEstimateModelOut=False, saveTrainData=False, saveEstimateData=False):
        self._ValidateSave(fileName,saveTrainLocalZs,saveEstimateLocalZs,saveTrainModelOut,saveEstimateModelOut,saveTrainData,saveEstimateData)
        if fileName is None: return self._SaveRecord(saveTrainLocalZs,saveEstimateLocalZs,saveTrainModelOut,saveEstimateModelOut,saveTrainData,saveEstimateData,flatten=False)
        record=self._SaveRecord(saveTrainLocalZs,saveEstimateLocalZs,saveTrainModelOut,saveEstimateModelOut,saveTrainData,saveEstimateData,flatten=True)
        np.savez_compressed(fileName,**record)

    @classmethod
    def Load(cls, fileName, ModelFn, GlobalPriorFn=None, data=None, estimateData=None):
        cls._ValidateLoad(fileName,ModelFn,GlobalPriorFn,data)
        fileName = Path(fileName)
        if fileName.suffix.lower() != ".npz": fileName = fileName.with_name(fileName.name + ".npz")
        if ModelFn is None:
            if estimateData is not None: raise ValueError("estimateData requires a reconstructed Estimator.")
            return cls._LoadToDict(fileName)
        return cls._Load(fileName,ModelFn,GlobalPriorFn,data,estimateData)

    def _PrintMethodSummary(self,Method,output,samples,localZNames,globalNames,title=None):
        mode=getattr(Method,"_printMode",None)
        if mode in ("before","replace"): Method._Print(output,localZNames,globalNames,title)
        if mode!="replace":
            self._PrintSampleSummary(samples,localZNames,globalNames,title if mode!="before" else None)
        if mode=="after": Method._Print(output,localZNames,globalNames,None)

    def _PrintSampleSummary(self,samples,localZNames,globalNames,title=None):
        if title is not None: print(title)
        print(f"{'parameter':<20} {'mean':>10} {'std':>10} {'median':>10} {'2.5%':>10} {'97.5%':>10}")
        for prefix,names in (("__globalParam__",[] if globalNames is None else list(globalNames)),("__localZ__",list(localZNames))):
            for name in names:
                sampleName=f"{prefix}{name}"
                if sampleName not in samples: continue
                vals=np.asarray(samples[sampleName])
                shape=vals.shape[1:]
                if not shape: self._PrintSampleRow(name,vals)
                else:
                    for inds in np.ndindex(shape): self._PrintSampleRow(f"{name}[{','.join(map(str,inds))}]",vals[(slice(None),)+inds])

    def _PrintSampleRow(self,label,vals):
        print(f"{label:<20} {np.mean(vals):>10.3f} {np.std(vals):>10.3f} {np.median(vals):>10.3f} {np.percentile(vals,2.5):>10.3f} {np.percentile(vals,97.5):>10.3f}")

    def _EstimateMethod(self,EstimateLikelihoodFn,Method,nGlobalSamples=None,rngSeed=None,saveModelOut=False):
        postKey,runKey=random.split(self._NextKey(rngSeed),2)
        self._SetEstimateGlobals(nGlobalSamples,postKey)
        estimateData=self._GetEstimateData()
        nGlobalSamples=1 if nGlobalSamples is None else nGlobalSamples
        runKeys=random.split(runKey,nGlobalSamples)
        results=[]
        localZPosts=[]
        modelOutPosts=[]
        for i in range(nGlobalSamples):
            globs={name:value[i] for name,value in self._estimateGlobals.items()}
            cholesky=None if self._estimateCholesky is None else self._estimateCholesky[i]
            fitModel=functools.partial(self._RunMethodEstimate,EstimateLikelihoodFn,globs,cholesky,saveModelOut,**estimateData)
            samplePrefixes=("__localZ__",self._modelOutputPrefix) if saveModelOut else ("__localZ__",)
            result=Method._Fit(fitModel,runKeys[i],samplePrefixes)
            localZPosts.append(self._GetPost(result["samples"],"__localZ__"))
            if saveModelOut: modelOutPosts.append(self._GetPost(result["samples"],"__modelOutput__"))
            results.append(result)
        self._estimateLocalZs={} if not localZPosts or not localZPosts[0] else {name:jnp.stack([p[name] for p in localZPosts]) for name in localZPosts[0]}
        if saveModelOut: self._estimateModelOut={} if not modelOutPosts or not modelOutPosts[0] else {name:jnp.stack([p[name] for p in modelOutPosts]) for name in modelOutPosts[0]}
        jax.block_until_ready((self._estimateLocalZs,self._estimateModelOut))
        self._ClearJAX()
        return results

    def _EstimateNoEstimator(self,nGlobalSamples,nLocalZSamples,rngSeed=None,saveModelOut=False):
        postKey,sampleKey=random.split(self._NextKey(rngSeed),2)
        self._SetEstimateGlobals(nGlobalSamples,postKey)
        nGlobalSamples=1 if nGlobalSamples is None else nGlobalSamples
        estimateData=self._GetEstimateData()
        nEstimate=len(estimateData[next(iter(estimateData))])
        nLocal=len(self._localZNames)
        if nLocal>0:
            localZs=random.normal(sampleKey,(nGlobalSamples,nLocalZSamples,nEstimate,nLocal))
            if nLocal>1:
                localZs=jnp.einsum("gspi,gji->gspj",localZs,self._estimateCholesky)
            localZs={name:localZs[:,:,:,i] for i,name in enumerate(self._localZNames)}
        else: localZs={}
        self._estimateLocalZs=localZs
        if saveModelOut:
            self._estimateModelOut=self._RunModelSamples(self._estimateGlobals,self._estimateLocalZs,estimateData)

    def _RunModelSamples(self,globalParams,localZs,data):
        return vmap( vmap( vmap(self._ModelFn,in_axes=(None,0,0)),in_axes=(None,0,None)),in_axes=(0,0,None))(globalParams,localZs,data)

    def _GetRandomIndices(self,nSamples,length,RNGkey):
        return random.choice(RNGkey,length,shape=(nSamples,),replace=nSamples>length)

    def _GenLocalZsTraining(self,dataSize):
        nLocal=len(self._localZNames)
        localZsRaw=npo.sample("__localZRaw__",dist.Normal(0.0,1.0).expand((dataSize,nLocal)))
        localZs=localZsRaw
        if nLocal>1:
            choleskySample=npo.sample("__choleskySample__",dist.LKJCholesky(nLocal,concentration=self._lkjConcentration))
            cholesky=npo.deterministic("__cholesky__",choleskySample)
            localZs=localZs@cholesky.T
        return dict(zip(self._localZNames,localZs.T))

    def _RunMethodTrain(self,TrainLikelihoodFn,dataShapes,saveOutput,**modelData):
        dataLen=len(modelData[next(iter(modelData))])
        localZs=self._GenLocalZsTraining(dataLen) if self._localZNames else {}
        for name, value in localZs.items(): npo.deterministic(f"__localZ__{name}", value)
        globalDists=self._GlobalPriorFn(dataShapes) if self._GlobalPriorFn is not None else {}
        if not isinstance(globalDists,dict): raise TypeError("GlobalPriorFn must return a dictionary mapping global parameter names to NumPyro distributions.")
        globalParams={}
        for name,distribution in globalDists.items():
            if not isinstance(name,str): raise TypeError(f"GlobalPriorFn keys must be strings; got {type(name).__name__}.")
            if not name: raise ValueError("GlobalPriorFn keys cannot be empty strings.")
            if name.startswith("__"): raise ValueError(f"GlobalPriorFn key '{name}' cannot start with '__', which is reserved for BET internal sample sites.")
            globalParams[name]=npo.sample(name,distribution)
        if self._globalNames is None: self._globalNames=list(globalParams)
        for name,value in globalParams.items(): npo.deterministic(f"__globalParam__{name}",value)
        modelOut=vmap(self._ModelFn,in_axes=(None,0,0))(globalParams,localZs,modelData)
        if saveOutput:
            for name,value in modelOut.items(): npo.deterministic(f"__modelOutput__{name}",value)
        self._ApplyLikelihoodFn(TrainLikelihoodFn,globalParams,localZs,modelData,modelOut)

    def _GenLocalZsEstimation(self,cholesky,dataSize):
        nLocal=len(self._localZNames)
        localZsRaw=npo.sample("__localZRaw__",dist.Normal(0.0,1.0).expand((dataSize,nLocal)))
        localZs=localZsRaw
        if nLocal>1:
            localZs=localZs @ cholesky.T
        return dict(zip(self._localZNames,localZs.T))

    def _RunMethodEstimate(self,EstimateLikelihoodFn,globalParams,cholesky,saveOutput,**modelData):
        dataLen=len(modelData[next(iter(modelData))])
        localZs=self._GenLocalZsEstimation(cholesky,dataLen) if self._localZNames else {}
        for name,value in localZs.items(): npo.deterministic(f"__localZ__{name}",value)
        modelOut=vmap(self._ModelFn,in_axes=(None,0,0))(globalParams,localZs,modelData)
        if saveOutput:
            for name,value in modelOut.items(): npo.deterministic(f"__modelOutput__{name}",value)
        self._ApplyLikelihoodFn(EstimateLikelihoodFn,globalParams,localZs,modelData,modelOut)

    def _ApplyLikelihoodFn(self,LikelihoodFn,globalParams,localZs,modelData,modelOut):
        likelihoods=vmap(LikelihoodFn,in_axes=(None,0,0,0))(globalParams,localZs,modelData,modelOut)
        if not isinstance(likelihoods,dict): raise TypeError("LikelihoodFn must return a dictionary mapping sample-site names to (observation, distribution) tuples.")
        if not likelihoods: raise ValueError("LikelihoodFn must return at least one likelihood.")
        for name,value in likelihoods.items():
            if not isinstance(name,str): raise TypeError(f"LikelihoodFn keys must be strings; got {type(name).__name__}.")
            if not name: raise ValueError("LikelihoodFn keys cannot be empty strings.")
            if name.startswith("__"): raise ValueError(f"LikelihoodFn key '{name}' cannot start with '__', which is reserved for BET internal sample sites.")
            if not isinstance(value,tuple) or len(value)!=2: raise TypeError(f"LikelihoodFn['{name}'] must be an (observation, distribution) tuple.")
            observation,distribution=value
            if not isinstance(distribution,dist.Distribution): raise TypeError(f"LikelihoodFn['{name}'][1] must be a NumPyro Distribution; got {type(distribution).__name__}.")
            npo.sample(name,distribution,obs=observation)

    def _NextKey(self,rngSeed=None):
        if rngSeed is not None:
            self._key=random.PRNGKey(rngSeed)
        self._key,key=random.split(self._key)
        return key

    def _GetTrainData(self):
        return { k: v[jnp.asarray(self._trainDataIdxs)] for k, v in self._data.items() }

    def _NormalizeEstimateData(self,estimateData):
        if not isinstance(estimateData,dict): raise TypeError("estimateData must be a dictionary.")
        if estimateData.keys()!=self._data.keys(): raise ValueError("estimateData must match the original data keys.")
        estimateData={k:jnp.asarray(v) if isinstance(v,(int,float,complex,bool,np.number,np.bool_)) else v for k,v in estimateData.items()}
        if all(isinstance(v,(np.ndarray,jax.Array)) and v.ndim==self._data[k].ndim-1 for k,v in estimateData.items()):
            estimateData={k:jnp.expand_dims(v,0) for k,v in estimateData.items()}
        self._CheckModelData(estimateData)
        if any(v.ndim!=self._data[k].ndim for k,v in estimateData.items()): raise ValueError("estimateData must consistently represent a single individual or a batch.")
        return estimateData

    def _GetEstimateData(self):
        if self._estimateData is not None: return self._estimateData
        if self._estimateDataIdxs is None: raise ValueError("Estimation data is unavailable; it may not have been saved.")
        return { k: v[jnp.asarray(self._estimateDataIdxs)] for k, v in self._data.items() }

    def _GetNTrainSamples(self):
        if self._trainGlobals: return len(next(iter(self._trainGlobals.values())))
        if self._trainLocalZs: return len(next(iter(self._trainLocalZs.values())))
        if self._trainCholesky is not None: return len(self._trainCholesky)
        return 0

    def _GetFnName(self,Fn):
        if Fn is None: return None
        if isinstance(Fn, functools.partial): return Fn.func.__name__
        return getattr(Fn, "__name__", type(Fn).__name__)

    def _ResolveMethod(self,Method,estimate=False):
        if not inspect.isclass(Method): return Method
        params=None
        if estimate and self._estimateParams is not None and self._estimateParams.get("mode")=="Method" and self._estimateParams.get("methodName") is not None:
            params=self._estimateParams
        elif self._trainParams is not None:
            params=self._trainParams
        if params is None: raise RuntimeError(f"{Method.__name__} was passed as a Method class, but no saved Method configuration is available.")
        savedName=params.get("methodName")
        if Method.__name__!=savedName:
            warnings.warn(f"Method class {Method.__name__} does not match the saved Method {savedName}. Using the saved {savedName} constructor arguments with {Method.__name__}.",stacklevel=2)
        args=params.get("methodArgs")
        if args is None: raise RuntimeError(f"No saved constructor arguments are available for Method {savedName}.")
        try: return Method(**args)
        except Exception as e: raise RuntimeError(f"Could not reconstruct saved Method {savedName} from its saved constructor arguments.") from e

    def _GetPost(self,post, prefix): 
        ret = { name.removeprefix(prefix): value for name, value in post.items() if name.startswith(prefix) }
        if not ret: return {}
        return ret


    def _SaveRecord(self,saveTrainLocalZs=True,saveEstimateLocalZs=True,saveTrainModelOut=False,saveEstimateModelOut=False,saveTrainData=False,saveEstimateData=False,flatten=True):
        record={}
        self._AddInfo(record,"meta",flatten,{
            "localZNames":np.asarray(self._localZNames,dtype=str),
            "globalNames":None if self._globalNames is None else np.asarray(self._globalNames,dtype=str),
            "lkjConcentration":self._lkjConcentration,
            "modelFnName":self._modelFnName,
            "globalPriorFnName":self._globalPriorFnName})
        self._AddInfo(record,"state",flatten,{"trainDataIdxs":self._trainDataIdxs,"estimateDataIdxs":self._estimateDataIdxs,"rngKey":self._key})
        self._AddInfo(record,"trainParams",flatten,self._trainParams)
        self._AddInfo(record,"estimateParams",flatten,self._estimateParams)
        self._AddInfo(record,"trainGlobals",flatten,self._trainGlobals)
        if self._trainCholesky is not None: record["trainCholesky"]=np.asarray(self._trainCholesky)
        if saveTrainLocalZs: self._AddInfo(record,"trainLocalZs",flatten,self._trainLocalZs)
        if saveEstimateLocalZs and self._estimateLocalZs:
            self._AddInfo(record,"estimateGlobals",flatten,self._estimateGlobals)
            self._AddInfo(record,"estimateLocalZs",flatten,self._estimateLocalZs)
            if self._estimateCholesky is not None: record["estimateCholesky"]=np.asarray(self._estimateCholesky)
        if saveTrainModelOut and self._trainModelOut is not None: self._AddInfo(record,"trainModelOut",flatten,self._trainModelOut)
        if saveEstimateModelOut and self._estimateModelOut is not None: self._AddInfo(record,"estimateModelOut",flatten,self._estimateModelOut)
        if saveTrainData: self._AddInfo(record,"data",flatten,self._data)
        if saveEstimateData: self._AddInfo(record,"estimateData",flatten,self._estimateData)
        return record

    @classmethod
    def _Load(cls,fileName,ModelFn,GlobalPriorFn=None,data=None,estimateData=None):
        with np.load(fileName,allow_pickle=False) as record:
            meta=cls._GetInfo(record,"meta")
            state=cls._GetInfo(record,"state")
            savedData=cls._GetInfo(record,"data")
            if data is None:
                if not savedData: raise ValueError("data must be provided because the saved framework does not contain the original model data.")
                data=savedData
            localZNames=meta.get("localZNames")
            localZNames=[] if localZNames is None else list(localZNames)
            framework=cls(data,ModelFn,localZNames=localZNames,GlobalPriorFn=GlobalPriorFn,lkjConcentration=meta["lkjConcentration"])
            globalNames=meta.get("globalNames")
            framework._globalNames=None if globalNames is None else list(globalNames)
            framework._trainParams=cls._GetInfo(record,"trainParams") or None
            framework._estimateParams=cls._GetInfo(record,"estimateParams") or None
            framework._trainGlobals={name:jnp.asarray(value) for name,value in cls._GetInfo(record,"trainGlobals").items()}
            framework._trainLocalZs={name:jnp.asarray(value) for name,value in cls._GetInfo(record,"trainLocalZs").items()}
            framework._trainCholesky=jnp.asarray(record["trainCholesky"]) if "trainCholesky" in record.files else None
            framework._estimateGlobals={name:jnp.asarray(value) for name,value in cls._GetInfo(record,"estimateGlobals").items()}
            framework._estimateLocalZs={name:jnp.asarray(value) for name,value in cls._GetInfo(record,"estimateLocalZs").items()}
            framework._estimateCholesky=jnp.asarray(record["estimateCholesky"]) if "estimateCholesky" in record.files else None
            trainModelOut=cls._GetInfo(record,"trainModelOut")
            estimateModelOut=cls._GetInfo(record,"estimateModelOut")
            framework._trainModelOut={name:jnp.asarray(value) for name,value in trainModelOut.items()} if trainModelOut else None
            framework._estimateModelOut={name:jnp.asarray(value) for name,value in estimateModelOut.items()} if estimateModelOut else None
            framework._trainDataIdxs=None if state.get("trainDataIdxs") is None else np.asarray(state["trainDataIdxs"])
            framework._estimateData=cls._GetInfo(record,"estimateData") or None
            framework._estimateDataIdxs=None if state.get("estimateDataIdxs") is None else np.asarray(state["estimateDataIdxs"])
            if estimateData is not None:
                if framework._estimateParams is None: raise ValueError("Cannot supply estimateData when no estimation was saved.")
                estimateData=framework._NormalizeEstimateData(estimateData)
                nEstimate=framework._estimateParams.get("nEstimate")
                if nEstimate is None:
                    if framework._estimateDataIdxs is not None: nEstimate=len(framework._estimateDataIdxs)
                    elif framework._estimateData is not None: nEstimate=len(next(iter(framework._estimateData.values())))
                    elif framework._estimateLocalZs: nEstimate=next(iter(framework._estimateLocalZs.values())).shape[2]
                    elif framework._estimateModelOut: nEstimate=next(iter(framework._estimateModelOut.values())).shape[2]
                if nEstimate is None: raise ValueError("Cannot verify the number of saved estimation individuals.")
                if len(next(iter(estimateData.values())))!=nEstimate: raise ValueError("estimateData must match the saved estimation individual count.")
                framework._estimateData=estimateData
                framework._estimateDataIdxs=None
            framework._key=None if state.get("rngKey") is None else jnp.asarray(state["rngKey"])
            savedModelFnName=meta.get("modelFnName")
            currentModelFnName=framework._GetFnName(ModelFn)
            if savedModelFnName!=currentModelFnName: warnings.warn(f"Saved ModelFn was '{savedModelFnName}', but the supplied ModelFn is '{currentModelFnName}'.",RuntimeWarning)
            savedGlobalPriorFnName=meta.get("globalPriorFnName")
            currentGlobalPriorFnName=framework._GetFnName(GlobalPriorFn)
            if savedGlobalPriorFnName!=currentGlobalPriorFnName: warnings.warn(f"Saved GlobalPriorFn was '{savedGlobalPriorFnName}', but the supplied GlobalPriorFn is '{currentGlobalPriorFnName}'.",RuntimeWarning)
        return framework

    @staticmethod
    def _LoadToDict(path):
        with np.load(path,allow_pickle=False) as flat:
            record={}
            for key,value in flat.items():
                parts=key.split("/")
                if len(parts)==1:
                    record[key]=value.item() if value.ndim==0 else value
                    continue
                if len(parts) not in (2,3): raise ValueError(f"Invalid saved key '{key}'.")
                prefix,name=parts[:2]
                if not prefix or not name: raise ValueError(f"Invalid saved key '{key}'.")
                if len(parts)==3 and parts[2]!="__none__": raise ValueError(f"Invalid saved key '{key}'.")
                if prefix not in record: record[prefix]={}
                record[prefix][name]=None if len(parts)==3 else (value.item() if value.ndim==0 else value)
        return record

    @staticmethod
    def _AddInfo(record,prefix,flatten,info):
        if info is None: return
        if not flatten:
            record[prefix]=info
            return
        for name,value in info.items():
            if not isinstance(name,str): raise TypeError(f"Saved dictionary keys must be strings; got {type(name).__name__}.")
            if not name: raise ValueError("Saved dictionary keys cannot be empty.")
            if "/" in name: raise ValueError(f"Saved dictionary key '{name}' cannot contain '/'.")
            if value is None: record[f"{prefix}/{name}/__none__"]=np.asarray(True)
            elif isinstance(value,dict):
                for subName,subValue in value.items():
                    if not isinstance(subName,str) or not subName or "/" in subName: raise ValueError(f"Invalid nested saved key '{subName}'.")
                    if subValue is None: record[f"{prefix}/{name}.{subName}/__none__"]=np.asarray(True)
                    else: record[f"{prefix}/{name}.{subName}"]=np.asarray(subValue)
            else: record[f"{prefix}/{name}"]=np.asarray(value)

    @staticmethod
    def _GetInfo(record,prefix):
        info={}
        start=f"{prefix}/"
        noneSuffix="/__none__"
        keys=record.files if hasattr(record,"files") else record.keys()
        for key in keys:
            if not key.startswith(start): continue
            name=key.removeprefix(start)
            isNone=name.endswith(noneSuffix)
            if isNone: name=name.removesuffix(noneSuffix)
            if not name or "/" in name: raise ValueError(f"Invalid saved key '{key}'.")
            value=None if isNone else record[key]
            value=value if value is None or value.ndim else value.item()
            if "." in name:
                parent,child=name.split(".",1)
                info.setdefault(parent,{})[child]=value
            else: info[name]=value
        return info

    def _ValidateInit(self,data,ModelFn,localZNames,GlobalPriorFn,lkjConcentration,rngSeed):
        self._CheckModelData(data)
        self._CheckCallable(ModelFn,"ModelFn",3)
        self._CheckCallable(GlobalPriorFn,"GlobalPriorFn",1,optional=True)
        if localZNames is not None:
            if not isinstance(localZNames,(list,tuple)): raise TypeError("localZNames must be a list or tuple of strings, or None.")
            for i,name in enumerate(localZNames):
                if not isinstance(name,str): raise TypeError(f"localZNames[{i}] must be a string; got {type(name).__name__}.")
                if not name: raise ValueError(f"localZNames[{i}] cannot be empty.")
            if len(set(localZNames))!=len(localZNames): raise ValueError("localZNames cannot contain duplicate names.")
        try: concentration=np.asarray(lkjConcentration)
        except Exception as e: raise TypeError("lkjConcentration must be a positive finite real scalar.") from e
        if concentration.ndim!=0: raise TypeError("lkjConcentration must be a scalar.")
        if not np.issubdtype(concentration.dtype,np.number) or np.issubdtype(concentration.dtype,np.complexfloating): raise TypeError("lkjConcentration must be a real numeric scalar.")
        concentration=concentration.item()
        if not np.isfinite(concentration): raise ValueError("lkjConcentration must be finite.")
        if concentration<=0: raise ValueError("lkjConcentration must be > 0.")
        if rngSeed is not None: self._CheckNonnegativeInt(rngSeed,"RNG seed")

    def _ValidateTrain(self,trainDataIdxs,TrainLikelihoodFn,Method,printSummary,rngSeed,saveLocalZs,saveModelOut):
        self._CheckIndices(trainDataIdxs,len(self._data[next(iter(self._data))]),"trainDataIdxs")
        self._CheckCallable(TrainLikelihoodFn,"TrainLikelihoodFn",4)
        self._CheckMethod(Method,"Method")
        self._CheckBool(printSummary,"printSummary"); self._CheckBool(saveLocalZs,"saveLocalZs"); self._CheckBool(saveModelOut,"saveModelOut")
        self._CheckRngAvailable(rngSeed)

    def _ValidateEstimate(self,estimateData,EstimateLikelihoodFn,Method,nGlobalSamples,nLocalZSamples,printSummary,rngSeed,saveModelOut):
        if self._trainParams is None: raise RuntimeError("Train() must be run before Estimate().")
        if not self._localZNames: raise RuntimeError("Estimate() requires at least one local Z.")
        if not isinstance(estimateData,dict): self._CheckIndices(estimateData,len(self._data[next(iter(self._data))]),"estimateData")
        self._CheckCallable(EstimateLikelihoodFn,"EstimateLikelihoodFn",4,optional=True)
        if nGlobalSamples is not None: self._CheckPositiveInt(nGlobalSamples,"nGlobalSamples")
        if EstimateLikelihoodFn is None:
            if Method is not None: raise ValueError("Method must be None when EstimateLikelihoodFn is None.")
            self._CheckPositiveInt(nLocalZSamples,"nLocalZSamples")
        else: self._CheckMethod(Method,"Method")
        self._CheckBool(printSummary,"printSummary"); self._CheckBool(saveModelOut,"saveModelOut")
        self._CheckRngAvailable(rngSeed)

    def _ValidateScoreTrainSamples(self,ScoreFn,nSamples,rngSeed):
        if self._trainParams is None: raise RuntimeError("Train() must be run before ScoreTrainSamples().")
        self._CheckCallable(ScoreFn,"ScoreFn",2)
        if nSamples is not None:
            self._CheckPositiveInt(nSamples,"nSamples"); self._CheckRngAvailable(rngSeed)
        if self._trainModelOut is None and self._localZNames and not self._trainLocalZs: raise RuntimeError("ScoreTrainSamples() requires saved training local Zs or saved training model outputs when the model has local Zs.")

    def _ValidateScoreEstimateSamples(self,ScoreFn,nSamples,rngSeed):
        if self._estimateParams is None: raise RuntimeError("Estimate() must be run before ScoreEstimateSamples().")
        if self._estimateModelOut is None and not self._estimateLocalZs: raise RuntimeError("ScoreEstimateSamples() requires saved estimate local Zs or saved estimate model outputs.")
        self._CheckCallable(ScoreFn,"ScoreFn",2)
        if nSamples is not None:
            self._CheckPositiveInt(nSamples,"nSamples"); self._CheckRngAvailable(rngSeed)

    def _ValidateSave(self,fileName,saveTrainLocalZs,saveEstimateLocalZs,saveTrainModelOut,saveEstimateModelOut,saveTrainData,saveEstimateData):
        if fileName is not None and not isinstance(fileName,(str,os.PathLike)): raise TypeError("fileName must be a string, path-like object, or None.")
        for value,name in ((saveTrainLocalZs,"saveTrainLocalZs"),(saveEstimateLocalZs,"saveEstimateLocalZs"),(saveTrainModelOut,"saveTrainModelOut"),(saveEstimateModelOut,"saveEstimateModelOut"),(saveTrainData,"saveTrainData"),(saveEstimateData,"saveEstimateData")): self._CheckBool(value,name)

    @classmethod
    def _ValidateLoad(cls,fileName,ModelFn,GlobalPriorFn,data):
        if not isinstance(fileName,(str,os.PathLike)): raise TypeError("fileName must be a string or path-like object.")
        cls._CheckCallable(ModelFn,"ModelFn",3,optional=True)
        cls._CheckCallable(GlobalPriorFn,"GlobalPriorFn",1,optional=True)
        if data is not None: cls._CheckModelData(data)

    def _SetTrainState(self,trainDataIdxs,TrainLikelihoodFn,Method):
        self._trainParams={"trainLikelihoodName":self._GetFnName(TrainLikelihoodFn),"methodName":type(Method).__name__,"methodArgs":Method._SaveArgs()}
        self._trainDataIdxs=trainDataIdxs
        self._globalNames=None
        self._trainGlobals={}
        self._trainLocalZs={}
        self._trainCholesky=None
        self._trainModelOut=None

    def _SetEstimateState(self,estimateData,EstimateLikelihoodFn,Method,nGlobalSamples,nLocalZSamples):
        self._estimateParams={"mode":"NoMethod" if EstimateLikelihoodFn is None else "Method","nGlobalSamples":nGlobalSamples,"nLocalZSamples":nLocalZSamples if EstimateLikelihoodFn is None else None,"estimateLikelihoodName":self._GetFnName(EstimateLikelihoodFn),"methodName":None if Method is None else type(Method).__name__,"methodArgs":None if Method is None else Method._SaveArgs()}
        self._estimateDataIdxs=None if isinstance(estimateData,dict) else estimateData
        self._estimateData=estimateData if isinstance(estimateData,dict) else None
        self._estimateParams["nEstimate"]=len(next(iter(estimateData.values()))) if isinstance(estimateData,dict) else len(estimateData)
        self._estimateGlobals={}
        self._estimateLocalZs={}
        self._estimateCholesky=None
        self._estimateModelOut=None

    def _SetEstimateGlobals(self,nGlobalSamples,RNGkey):
        if nGlobalSamples is None:
            self._estimateGlobals={name:jnp.expand_dims(jnp.median(value,axis=0),axis=0) for name,value in self._trainGlobals.items()}
            self._estimateCholesky=None if self._trainCholesky is None else jnp.expand_dims(jnp.median(self._trainCholesky,axis=0), axis=0)
        else:
            nTrainSamples=self._GetNTrainSamples()
            if nTrainSamples==0:
                raise RuntimeError("No saved training posterior draws are available for nGlobalSamples; save global parameters, local Zs, or Cholesky draws, or use nGlobalSamples=None.")
            idxs=self._GetRandomIndices(nGlobalSamples,nTrainSamples,RNGkey)
            self._estimateGlobals={ name:value[idxs] for name,value in self._trainGlobals.items() }
            self._estimateCholesky=None if self._trainCholesky is None else self._trainCholesky[idxs]

    @staticmethod
    def _CheckBool(value,name):
        if not isinstance(value,(bool,np.bool_)): raise TypeError(f"{name} must be bool; got {type(value).__name__}.")

    @staticmethod
    def _CheckPositiveInt(value,name):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)): raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
        if value<=0: raise ValueError(f"{name} must be > 0.")

    @staticmethod
    def _CheckNonnegativeInt(value,name):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)): raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
        if value<0: raise ValueError(f"{name} must be >= 0.")

    @staticmethod
    def _CheckCallable(fn,name,nArgs,optional=False):
        if fn is None:
            if optional: return
            raise TypeError(f"{name} cannot be None.")
        if not callable(fn): raise TypeError(f"{name} must be callable; got {type(fn).__name__}.")
        try: signature=inspect.signature(fn)
        except (TypeError,ValueError): return
        try: signature.bind(*([None]*nArgs))
        except TypeError as e: raise TypeError(f"{name} must accept {nArgs} positional argument{'s' if nArgs!=1 else ''}. Framework call will be incompatible with signature {signature}.") from e

    @staticmethod
    def _CheckMethod(estimator,name,optional=False):
        if estimator is None and optional: return
        from .MethodValidation import ValidateMethod
        ValidateMethod(estimator)


    @staticmethod
    def _CheckModelData(data):
        if not isinstance(data,(dict,np.lib.npyio.NpzFile)): raise TypeError("data must be a dictionary.")
        if len(data)==0: raise ValueError("data cannot be empty.")
        dataSize=None
        for name,value in data.items():
            if not isinstance(name,str): raise TypeError(f"data keys must be strings; got {type(name).__name__}.")
            if not name: raise ValueError("data keys cannot be empty strings.")
            if not isinstance(value,(jax.Array,np.ndarray)): raise TypeError(f"data['{name}'] must be a JAX or NumPy array; got {type(value).__name__}.")
            if value.ndim==0: raise ValueError(f"data['{name}'] must have at least one dimension because its first dimension represents data entries.")
            if dataSize is None: dataSize=len(value)
            elif len(value)!=dataSize: raise ValueError(f"All arrays in data must have the same first dimension. Expected {dataSize}, but data['{name}'] has length {len(value)}.")
        if dataSize==0: raise ValueError("data must contain at least one data entry.")

    @staticmethod
    def _CheckIndices(indices,dataSize,name):
        if not isinstance(indices,(list,tuple,np.ndarray,jax.Array)): raise TypeError(f"{name} must be a list, tuple, NumPy array, or JAX array.")
        arr=np.asarray(indices)
        if arr.ndim!=1: raise ValueError(f"{name} must be one-dimensional.")
        if len(arr)==0: raise ValueError(f"{name} cannot be empty.")
        if not np.issubdtype(arr.dtype,np.integer): raise TypeError(f"{name} must contain integers.")
        if np.any(arr<0): raise ValueError(f"{name} cannot contain negative indices.")
        if np.any(arr>=dataSize): raise IndexError(f"{name} contains an index outside data, which contains {dataSize} entries.")
        if len(np.unique(arr))!=len(arr): raise ValueError(f"{name} cannot contain duplicate indices.")

    def _CheckRngAvailable(self,rngSeed):
        if rngSeed is not None:
            self._CheckNonnegativeInt(rngSeed,"RNG seed")
            return
        if self._key is None: raise ValueError("An RNG seed must be provided either when constructing the framework or for this call.")

    def _ClearTrainState(self):
        self._trainParams=None
        self._trainDataIdxs=None
        self._trainGlobals={}
        self._trainLocalZs={}
        self._trainCholesky=None
        self._trainModelOut=None

    def _ClearEstimateState(self):
        self._estimateParams=None
        self._estimateDataIdxs=None
        self._estimateData=None
        self._estimateGlobals={}
        self._estimateLocalZs={}
        self._estimateCholesky=None
        self._estimateModelOut=None

    def _ClearJAX(self):
        jax.clear_caches()
        gc.collect()
