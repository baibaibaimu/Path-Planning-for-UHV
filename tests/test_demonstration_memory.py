import copy
import numpy as np
import pytest

def arrays():
    obs=np.zeros((4,9,3,4),np.uint8);obs[:,7]=20
    mask=np.ones((4,3),bool);actions=np.zeros(4,np.int64)
    return obs,mask,actions

def memory():
    from valve_rl.demonstration_memory import DemonstrationMemory
    return DemonstrationMemory(*arrays(),['train_a','train_b'],seed=13)

def test_owned_dataset_and_content_hash_are_independent_of_callers():
    from valve_rl.demonstration_memory import DemonstrationMemory
    obs,masks,acts=arrays();pool=DemonstrationMemory(obs,masks,acts,['train_a'],13)
    digest=pool.state_dict()['dataset_sha256'];obs.fill(255);masks.fill(False);acts.fill(2)
    sample=pool.sample(7)
    assert sample['observations'].max()==20 and sample['masks'].all() and not sample['actions'].any()
    assert pool.state_dict()['dataset_sha256']==digest

def test_sampler_continuation_is_exact_and_does_not_touch_global_rng():
    from valve_rl.demonstration_memory import DemonstrationMemory
    pool=memory();pool.sample(3);state=pool.state_dict()
    clone=DemonstrationMemory.from_state_dict(state)
    before=np.random.get_state()
    a,b=pool.sample(9),clone.sample(9)
    for key in a:np.testing.assert_array_equal(a[key],b[key])
    after=np.random.get_state()
    np.testing.assert_array_equal(before[1],after[1])
    assert before[2:]==after[2:]
    assert clone.state_dict()['sample_calls']==2
    assert clone.state_dict()['sampled_observations']==12

@pytest.mark.parametrize('kind',['illegal','empty_mask','bad_shape','wrong_dtype','empty_ids','duplicate_ids'])
def test_invalid_demonstrations_are_rejected(kind):
    from valve_rl.demonstration_memory import DemonstrationMemory
    obs,mask,acts=arrays();ids=['train_a']
    if kind=='illegal':mask[0,0]=False
    if kind=='empty_mask':mask[0]=False
    if kind=='bad_shape':mask=mask[:-1]
    if kind=='wrong_dtype':obs=obs.astype(np.float32)
    if kind=='empty_ids':ids=[]
    if kind=='duplicate_ids':ids=['a','a']
    with pytest.raises(ValueError):DemonstrationMemory(obs,mask,acts,ids,13)

def test_modified_checkpoint_data_is_rejected():
    from valve_rl.demonstration_memory import DemonstrationMemory
    state=memory().state_dict();state['observations'][0,0,0,0]=255
    with pytest.raises(ValueError,match='checksum'):
        DemonstrationMemory.from_state_dict(state)
