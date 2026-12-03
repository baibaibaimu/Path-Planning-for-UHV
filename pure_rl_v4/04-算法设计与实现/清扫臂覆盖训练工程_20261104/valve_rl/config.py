"""Validated experiment presets and portable source fingerprints."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,math,re
import yaml

VARIANTS={
    'full':dict(dueling=True,prioritized=True,n_step=3,double=False),
    'no_nstep':dict(dueling=True,prioritized=True,n_step=1,double=False),
    'no_per':dict(dueling=True,prioritized=False,n_step=3,double=False),
    'no_dueling':dict(dueling=False,prioritized=True,n_step=3,double=False),
    'proxy_full':dict(dueling=True,prioritized=True,n_step=3,double=False),
    'vanilla_dqn':dict(dueling=False,prioritized=False,n_step=1,double=False),
    'double_dqn':dict(dueling=False,prioritized=False,n_step=1,double=True),
}
BASE_DEFAULTS={
    'decision_mode':'node','action_mode':'local','reward_kind':'structured',
    'seeds':[101,202,303,404,505],'variants':list(VARIANTS),'run_type':'formal',
    'execution':dict(speed=1.,clean_rate=1.,turn_time=3.,overlap_fraction=.5,repeat_clean=True,continuous_service=True,lateral_clean_radius=0),
    'environment':dict(max_steps=600,time_scale=1000.,node_extra_times={}),
    'rewards':dict(time_weight=.02,node_time_weight=.02,first_clean_weight=1.,repeat_clean_weight=.5,
                   milestone_thresholds=[.25,.5,.75,.9],milestone_bonuses=[2.,4.,6.,8.],
                   completion_bonus=20.,failure_penalty=20.,frontier_weight=0.,frontier_distance_cap=10.),
    'agent':dict(hidden=128,lr=.0003,gamma=1.,batch_size=64,capacity=20000,
                 target_interval=1000,learn_every=4,n_step=3,prioritized=True,
                 dueling=True,double=False,alpha=.6,beta_start=.4,
                 beta_steps=250000,grad_clip=10.,learning_starts=1000,
                 priority_epsilon=1e-6,pool_shape=[4,8],cpu_threads=1,deterministic=True,
                 importance_normalization='global',budget_encoding='bytes',
                 demonstration_weight=0.,demonstration_batch_size=64),
    'training':dict(steps=1000000,epsilon_start=1.,epsilon_end=.05,
                    epsilon_decay_steps=400000,checkpoint_every=25000,
                    validate_every=10000,log_every=1000),
}

def validate_config(config):
    radius=config['execution'].get('lateral_clean_radius',0)
    if type(radius) is not int or radius<0:
        raise ValueError('execution.lateral_clean_radius must be a nonnegative integer')
    warm=config.get('warm_start')
    weight=config['agent'].get('demonstration_weight',0.)
    batch=config['agent'].get('demonstration_batch_size',64)
    if isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or weight<0:
        raise ValueError('demonstration_weight must be finite and nonnegative')
    if type(batch) is not int or batch<1:raise ValueError('demonstration_batch_size must be a positive integer')
    if weight>0 and not warm:raise ValueError('persistent demonstrations require warm_start')
    if warm is not None:
        keys={'model','model_sha256','source_interactions','behavior_updates','batch_size',
              'learning_rate','batch_seed','demonstrator'}
        if not isinstance(warm,dict) or set(warm)!=keys:
            raise ValueError('warm_start must declare the exact supported initialization keys')
        if not isinstance(warm['model'],str) or not warm['model'].strip():
            raise ValueError('warm_start.model must be a path')
        if not isinstance(warm['model_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',warm['model_sha256']):
            raise ValueError('warm_start.model_sha256 must be a SHA256 checksum')
        for key,minimum in [('source_interactions',1),('behavior_updates',0),('batch_size',1),('batch_seed',0)]:
            if type(warm[key]) is not int or warm[key]<minimum:
                raise ValueError(f'warm_start.{key} must be an integer >= {minimum}')
        if (isinstance(warm['learning_rate'],bool) or not isinstance(warm['learning_rate'],(int,float))
                or not math.isfinite(warm['learning_rate']) or warm['learning_rate']<=0):
            raise ValueError('warm_start.learning_rate must be positive and finite')
        if warm['demonstrator'] not in ('time_greedy','source_policy'):
            raise ValueError('warm_start.demonstrator must be time_greedy or source_policy')
    refinement=config.get('trajectory_refinement')
    if refinement is not None:
        if not isinstance(refinement,dict) or set(refinement)!={'enabled','candidate_limit','iterations','cache'}:
            raise ValueError('trajectory_refinement must declare the supported options')
        if type(refinement['enabled']) is not bool:raise ValueError('refinement enabled must be boolean')
        for field in ('candidate_limit','iterations'):
            if type(refinement[field]) is not int or refinement[field]<1:
                raise ValueError('refinement search budgets must be positive integers')
        if refinement['cache'] is not None and (not isinstance(refinement['cache'],str) or not refinement['cache'].strip()):
            raise ValueError('refinement cache must be a path or null')
        if refinement['enabled'] and (not warm or warm['demonstrator']!='source_policy'):
            raise ValueError('refinement requires warm_start source_policy demonstrations')
    if config.get('decision_mode') not in ('node','grid'):raise ValueError('decision_mode must be node or grid')
    if config.get('action_mode') not in ('local','global'):raise ValueError('action_mode must be local or global')
    if config.get('reward_kind') not in ('structured','legacy','proxy'):raise ValueError('unknown reward_kind')
    if config['agent'].get('importance_normalization','global') not in ('global','batch_mean'):
        raise ValueError('importance_normalization must be global or batch_mean')
    encoding=config['agent'].get('budget_encoding','bytes')
    if not isinstance(encoding,str) or encoding not in ('bytes','decoded'):
        raise ValueError('budget_encoding must be bytes or decoded')
    variants=config.get('variants',[])
    if not variants or len(set(variants))!=len(variants) or any(v not in VARIANTS for v in variants):
        raise ValueError('variants must be distinct known variant IDs')
    seeds=config.get('seeds',[])
    if not seeds or len(set(seeds))!=len(seeds) or any(not isinstance(s,int) or s<0 for s in seeds):
        raise ValueError('seeds must be distinct nonnegative integers')
    if config.get('run_type','formal') not in ('formal','smoke'):
        raise ValueError('run_type must be formal or smoke')
    for key in ['steps','epsilon_decay_steps','checkpoint_every','validate_every','log_every']:
        if int(config['training'][key])!=config['training'][key] or config['training'][key]<=0:
            raise ValueError(f'training.{key} must be a positive integer')
    a,b=config['training']['epsilon_start'],config['training']['epsilon_end']
    if not 0<=b<=a<=1:raise ValueError('epsilon must satisfy 0 <= end <= start <= 1')
    if not 1<=config['environment']['max_steps']<=65535 or config['environment']['time_scale']<=0:
        raise ValueError('positive max_steps and time_scale required')
    for group in ['execution','environment','agent','training']:
        for key,value in config[group].items():
            if isinstance(value,(int,float)) and not math.isfinite(value):raise ValueError(f'{group}.{key} must be finite')
    from .rewards import RewardConfig
    reward=RewardConfig(**config['rewards'])
    if reward.frontier_weight>0 and config['agent']['gamma']!=1.:
        raise ValueError('frontier guidance currently requires gamma=1 for episodic potential cancellation')
    return config

def load_config(path):
    path=Path(path).resolve()
    raw=yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(raw,dict):raise ValueError('configuration must be a YAML mapping')
    cfg=deepcopy(BASE_DEFAULTS)
    for key,value in raw.items():
        if key in ['execution','environment','agent','training','rewards']:
            if not isinstance(value,dict):raise ValueError(f'{key} must be a mapping')
            unknown=set(value)-set(cfg[key])
            if unknown:raise ValueError(f'unknown {key} keys: {sorted(unknown)}')
            cfg[key].update(value)
        else:cfg[key]=value
    if 'map' not in raw:raise ValueError('map path is required')
    cfg['map_path']=(path.parent/str(raw['map'])).resolve()
    if not cfg['map_path'].is_file():raise FileNotFoundError(cfg['map_path'])
    if raw.get('area_file'):
        cfg['area_path']=(path.parent/str(raw['area_file'])).resolve()
        if not cfg['area_path'].is_file():raise FileNotFoundError(cfg['area_path'])
    else:cfg['area_path']=None
    cfg['config_path']=path
    if cfg.get('trajectory_refinement') is not None:
        validate_config(cfg)
        cache=cfg['trajectory_refinement']['cache']
        cfg['refinement_cache_path']=(path.parent/cache).resolve() if cache else None
    if cfg.get('warm_start') is not None:
        validate_config(cfg)
        cfg['initial_model_path']=(path.parent/cfg['warm_start']['model']).resolve()
        if not cfg['initial_model_path'].is_file():raise FileNotFoundError(cfg['initial_model_path'])
        if hashlib.sha256(cfg['initial_model_path'].read_bytes()).hexdigest()!=cfg['warm_start']['model_sha256']:
            raise ValueError('warm_start model checksum differs')
    return validate_config(cfg)

def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if isinstance(value,Path):return str(value)
    if hasattr(value,'item'):return value.item()
    return value

def fingerprint(config):
    cfg=plain(config)
    for key in ['config_path','map_path','area_path','map','area_file','initial_model_path','refinement_cache_path']:cfg.pop(key,None)
    if config.get('trajectory_refinement') is not None:
        path=config.get('refinement_cache_path')
        cfg['refinement_cache_sha256']=hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None
    if config.get('warm_start'):
        actual=hashlib.sha256(config['initial_model_path'].read_bytes()).hexdigest()
        if actual!=config['warm_start']['model_sha256']:raise ValueError('warm_start model checksum differs')
        cfg['initial_model_sha256']=actual
    cfg['map_sha256']=hashlib.sha256(config['map_path'].read_bytes()).hexdigest()
    cfg['area_sha256']=hashlib.sha256(config['area_path'].read_bytes()).hexdigest() if config.get('area_path') else None
    cfg['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py')) if p.name!='analysis.py'}
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
