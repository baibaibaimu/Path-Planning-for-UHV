"""Immutable legal-action demonstrations with an independently resumable sampler."""
import copy
import hashlib
import json
import numpy as np


class DemonstrationMemory:
    def __init__(self,observations,masks,actions,task_ids,seed):
        obs,mask,act=map(np.asarray,(observations,masks,actions))
        if obs.dtype!=np.uint8 or obs.ndim!=4 or not len(obs) or any(d<1 for d in obs.shape):
            raise ValueError('demonstration observations must be nonempty uint8 [N,C,H,W]')
        if mask.dtype!=np.bool_ or mask.ndim!=2 or mask.shape[0]!=len(obs) or not mask.shape[1]:
            raise ValueError('demonstration masks must be bool [N,A]')
        if (act.dtype!=np.int64 or act.shape!=(len(obs),) or (act<0).any()
                or (act>=mask.shape[1]).any() or not mask[np.arange(len(obs)),act].all()):
            raise ValueError('demonstration actions must be legal int64 labels')
        if (not isinstance(task_ids,(list,tuple)) or not task_ids
                or any(not isinstance(t,str) or not t for t in task_ids) or len(set(task_ids))!=len(task_ids)):
            raise ValueError('demonstration task IDs must be distinct nonempty strings')
        self.observations,self.masks,self.actions=(np.ascontiguousarray(a).copy() for a in (obs,mask,act))
        self.task_ids=list(task_ids)
        for array in (self.observations,self.masks,self.actions):array.setflags(write=False)
        self.rng=np.random.default_rng(seed);self.sample_calls=self.sampled_observations=0
        digest=hashlib.sha256(json.dumps(self.task_ids,separators=(',',':')).encode())
        for array in (self.observations,self.masks,self.actions):
            digest.update(json.dumps([array.shape,array.dtype.str]).encode());digest.update(array.tobytes())
        self.dataset_sha256=digest.hexdigest()

    def sample(self,batch_size):
        if type(batch_size) is not int or batch_size<1:raise ValueError('positive demonstration batch size required')
        indices=self.rng.integers(len(self.actions),size=batch_size)
        self.sample_calls+=1;self.sampled_observations+=batch_size
        return dict(observations=self.observations[indices],masks=self.masks[indices],actions=self.actions[indices])

    def state_dict(self):
        return dict(schema='demonstration_memory_v1',observations=self.observations.copy(),
            masks=self.masks.copy(),actions=self.actions.copy(),task_ids=self.task_ids.copy(),
            dataset_sha256=self.dataset_sha256,rng_state=copy.deepcopy(self.rng.bit_generator.state),
            sample_calls=self.sample_calls,sampled_observations=self.sampled_observations)

    @classmethod
    def from_state_dict(cls,state):
        if not isinstance(state,dict) or state.get('schema')!='demonstration_memory_v1':
            raise ValueError('invalid demonstration memory schema')
        result=cls(state['observations'],state['masks'],state['actions'],state['task_ids'],0)
        if result.dataset_sha256!=state.get('dataset_sha256'):raise ValueError('demonstration dataset checksum differs')
        for key in ('sample_calls','sampled_observations'):
            if type(state.get(key)) is not int or state[key]<0:raise ValueError('invalid demonstration sampler counters')
            setattr(result,key,state[key])
        result.rng.bit_generator.state=copy.deepcopy(state['rng_state'])
        return result
