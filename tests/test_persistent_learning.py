from dataclasses import asdict
import copy
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from valve_rl.agent import AgentConfig,DQNAgent

def agent(weight=10.):
    return DQNAgent(AgentConfig(observation_shape=(9,3,4),num_actions=3,hidden=16,
        capacity=8,batch_size=2,n_step=1,learning_starts=0,learn_every=1,
        demonstration_weight=weight,demonstration_batch_size=4),13,'cpu')

def populate(a):
    obs=np.zeros(a.config.observation_shape,np.uint8);obs[7]=20
    for i in range(4):a.observe(obs,i%3,float(i+1),obs,True,np.zeros(3,bool))
    return obs

def attach(a):
    obs=np.zeros((4,*a.config.observation_shape),np.uint8);obs[:,7]=20
    a.set_demonstrations(obs,np.ones((4,3),bool),np.zeros(4,np.int64),['a','b'])
    return obs

@pytest.mark.parametrize('weight',[-1.,float('nan'),float('inf'),True])
def test_invalid_auxiliary_weight_rejected(weight):
    with pytest.raises(ValueError,match='demonstration_weight'):agent(weight)

def test_ready_active_learner_requires_demonstrations_before_sampling_replay():
    a=agent();populate(a);before=copy.deepcopy(a.replay.rng.bit_generator.state)
    with pytest.raises(RuntimeError,match='demonstration'):a.learn()
    assert a.replay.rng.bit_generator.state==before

def test_actual_learning_uses_joint_loss_but_online_priorities_use_only_td():
    a=agent();obs=populate(a);demo=attach(a)
    rng=copy.deepcopy(a.replay.rng.bit_generator.state)
    batch=a.replay.sample(2,beta=a.config.beta_start);a.replay.rng.bit_generator.state=rng
    with torch.no_grad():
        selected=a.online(torch.as_tensor(batch.obs)).gather(1,torch.as_tensor(batch.actions)[:,None]).squeeze(1)
        target=torch.as_tensor(batch.rewards)
        td=F.smooth_l1_loss(selected,target,reduction='none')
        expected_td=float((td*torch.as_tensor(batch.weights)).mean())
        expected_ce=float(F.cross_entropy(a.online(torch.as_tensor(demo)),torch.zeros(4,dtype=torch.long)))
        expected_priorities=(target-selected).abs().numpy()+a.config.priority_epsilon
    result=a.learn()
    assert result['td_loss']==pytest.approx(expected_td,rel=2e-6)
    assert result['demonstration_loss']==pytest.approx(expected_ce,rel=2e-6)
    assert result['loss']==pytest.approx(expected_td+10*expected_ce,rel=2e-6)
    assert result['demonstration_sampled_observations']==4
    assert len(a.replay)==4
    for index,value in zip(batch.indices,expected_priorities):assert a.replay.priorities[index]==pytest.approx(value)

def test_resume_preserves_demo_sampler_and_joint_optimizer_update():
    a=agent();populate(a);attach(a);a.learn();saved=a.state_dict()
    b=agent();b.load_state_dict(saved)
    assert a.learn()==b.learn()
    for x,y in zip(a.online.parameters(),b.online.parameters()):assert torch.equal(x,y)
    np.testing.assert_array_equal(a.demonstrations.sample(5)['actions'],b.demonstrations.sample(5)['actions'])

def test_zero_weight_retains_old_state_format_without_a_demo_pool():
    a=agent(0.);populate(a)
    assert 'demonstrations' not in a.state_dict()
    result=a.learn()
    assert 'demonstration_loss' not in result

def test_resume_missing_active_demo_pool_is_rejected():
    a=agent();populate(a);attach(a);state=a.state_dict();state.pop('demonstrations')
    with pytest.raises(ValueError,match='demonstration'):agent().load_state_dict(state)
