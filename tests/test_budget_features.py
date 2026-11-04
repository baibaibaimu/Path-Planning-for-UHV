import pytest
import torch


def observations(budgets, dtype=torch.uint8):
    data=torch.zeros((len(budgets),9,5,7),dtype=torch.uint8)
    data[:,:7]=torch.arange(7,dtype=torch.uint8)[None,:,None,None]*20
    for index,remaining in enumerate(budgets):
        data[index,7].fill_(remaining&255);data[index,8].fill_(remaining>>8)
    return data if dtype==torch.uint8 else data.to(dtype)/255


def feature_fn():
    from valve_rl import networks
    assert hasattr(networks,'observation_features'),'explicit budget feature transformation is missing'
    return networks.observation_features


def test_legacy_bytes_features_are_exact_and_do_not_mutate():
    raw=observations([1,255,256,600]);before=raw.clone()
    actual=feature_fn()(raw,'bytes',600)
    torch.testing.assert_close(actual,raw.float()/255,rtol=0,atol=0)
    assert torch.equal(raw,before)


def test_decoded_features_preserve_geometry_and_exact_integer_budget():
    values=[0,1,2,254,255,256,257,599,600]
    raw=observations(values);before=raw.clone()
    actual=feature_fn()(raw,'decoded',600)
    torch.testing.assert_close(actual[:,:7],raw[:,:7].float()/255,rtol=0,atol=0)
    torch.testing.assert_close(actual[:,7,0,0],torch.tensor(values)/600,rtol=0,atol=0)
    torch.testing.assert_close(actual[:,8,0,0],torch.tensor([v==1 for v in values],dtype=torch.float32))
    torch.testing.assert_close(actual[:,:,0:1,0:1].expand_as(actual),actual)
    assert torch.equal(raw,before)


def test_decode_removes_byte_carry_discontinuity():
    features=feature_fn()(observations([254,255,256,257]),'decoded',600)
    delta=features[1:,7,0,0]-features[:-1,7,0,0]
    torch.testing.assert_close(delta,torch.full((3,),1/600),rtol=1e-4,atol=1e-7)
    assert torch.count_nonzero(features[:,8])==0


def test_normalized_float_and_uint8_decoding_agree():
    raw=observations([1,255,256,600])
    torch.testing.assert_close(feature_fn()(raw.float()/255,'decoded',600),feature_fn()(raw,'decoded',600),rtol=0,atol=0)


def test_mode_changes_no_parameters_and_legacy_q_remains_identical():
    from valve_rl.networks import CNNQNetwork
    torch.manual_seed(31);legacy=CNNQNetwork((9,5,7),4,16)
    torch.manual_seed(31);decoded=CNNQNetwork((9,5,7),4,16,budget_encoding='decoded',budget_scale=600)
    assert legacy.state_dict().keys()==decoded.state_dict().keys()
    assert sum(p.numel() for p in legacy.parameters())==sum(p.numel() for p in decoded.parameters())
    for key,value in legacy.state_dict().items():assert torch.equal(value,decoded.state_dict()[key])
    raw=observations([1,255,256,600]);seen=[]
    handle=decoded.convolutions.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach().clone()))
    output=decoded(raw);handle.remove()
    assert output.shape==(4,4) and torch.isfinite(output).all()
    torch.testing.assert_close(seen[0],feature_fn()(raw,'decoded',600),rtol=0,atol=0)
    legacy_features=raw.float()/255
    hidden=legacy.shared(legacy.spatial_pool(legacy.convolutions(legacy_features)))
    advantage=legacy.advantage(hidden)
    expected=legacy.value(hidden)+advantage-advantage.mean(dim=1,keepdim=True)
    torch.testing.assert_close(legacy(raw),expected,rtol=0,atol=0)


@pytest.mark.parametrize('mode,scale,channels',[('unknown',600,9),('decoded',0,9),('decoded',True,9),('decoded',65536,9),('decoded',600,8)])
def test_invalid_budget_representation_is_rejected(mode,scale,channels):
    from valve_rl.networks import CNNQNetwork
    with pytest.raises(ValueError,match='budget'):
        CNNQNetwork((channels,5,7),4,16,budget_encoding=mode,budget_scale=scale)
