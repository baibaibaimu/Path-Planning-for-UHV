"""Training-only cycle edits, always scored by the shared physical environment."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,time
from .config import plain

TOLERANCE=1e-7

def _positive(value):
    if type(value) is not int or value<1:raise ValueError('refinement search budgets must be positive integers')

def nodes_of(graph,start,route):
    nodes=[start]
    for eid in route:
        if eid not in graph.edges:raise ValueError('unknown refinement edge')
        edge=graph.edges[eid];node=nodes[-1]
        if node not in (edge.u,edge.v):raise ValueError('disconnected refinement route')
        nodes.append(edge.v if node==edge.u else edge.u)
    return nodes

def candidate_routes(graph,start,route,limit,service_targets=None):
    """Edit closed subwalks; optional service bounds retain possible side coverage.

    The union is only a cheap feasibility bound. Physical replay still decides
    whether an edited route actually completes service in its traversal order.
    """
    _positive(limit);positions=defaultdict(list)
    for i,node in enumerate(nodes_of(graph,start,route)):positions[node].append(i)
    seen={tuple(route)};examined=yielded=0;targets=set(graph.surfaces)
    if service_targets is None:
        service_targets={eid:edge.surface_ids for eid,edge in graph.edges.items()}
    for visits in positions.values():
        for position,i in enumerate(visits):
            for j in visits[position+1:]:
                if j-i<2:continue
                segment=route[i:j];base=route[:i]+route[j:]
                edits=[('remove_cycle',base),('reverse_cycle',route[:i]+list(reversed(segment))+route[j:])]
                for k in visits:
                    if i<=k<=j:continue
                    at=k if k<i else k-(j-i)
                    edits.append(('move_cycle',base[:at]+segment+base[at:]))
                for kind,path in edits:
                    examined+=1
                    if examined>limit*64:return
                    key=tuple(path)
                    if not path or key in seen:continue
                    seen.add(key)
                    if set().union(*(service_targets[e] for e in path))!=targets:continue
                    yield kind,path
                    yielded+=1
                    if yielded>=limit:return

def execute_route(config,task,route):
    from .runner import make_env
    nodes_of(task.graph,task.start,route)
    env=make_env(config,task)
    for edge in route:
        if env.done:break
        env.step(env.action_for_edge(edge))
    result=env.summary();result['episode_return']=sum(result['reward_terms'].values())
    return result

def refine_route(config,task,original,candidate_limit=256,iterations=12):
    _positive(candidate_limit);_positive(iterations)
    current=execute_route(config,task,list(original))
    if not current['success']:raise ValueError('refinement requires a complete source trajectory')
    service_targets=None
    radius=config['execution'].get('lateral_clean_radius',0)
    if radius:
        from .physics import edge_service_targets
        service_targets={eid:edge_service_targets(task.graph,eid,lateral_clean_radius=radius)
                         for eid in task.graph.edges}
    trace=[];evaluations=simulated=0;start=time.perf_counter()
    for iteration in range(iterations):
        choices=list(candidate_routes(task.graph,task.start,current['route'],candidate_limit*16,
                                      service_targets=service_targets))
        choices.sort(key=lambda item:(len(item[1]),sum(task.graph.edges[e].length for e in item[1]),tuple(item[1])))
        winner=current;best_kind=None
        for kind,path in choices[:candidate_limit]:
            candidate=execute_route(config,task,path);evaluations+=1;simulated+=candidate['steps']
            if (candidate['success'] and candidate['elapsed']<winner['elapsed']-TOLERANCE
                    and candidate['episode_return']>current['episode_return']+TOLERANCE):
                winner=candidate;best_kind=kind
        if best_kind is None:break
        trace.append(dict(iteration=iteration+1,edit=best_kind,old_steps=current['steps'],new_steps=winner['steps'],
            old_elapsed=current['elapsed'],new_elapsed=winner['elapsed'],
            old_return=current['episode_return'],new_return=winner['episode_return']))
        current=winner
    return current,dict(trace=trace,candidate_evaluations=evaluations,simulated_actions=simulated,
        candidate_limit=candidate_limit,iteration_limit=iterations,generation_wall_seconds=time.perf_counter()-start)

def generation_key(config,tasks,task_ids):
    from .runner import make_env
    options=config['trajectory_refinement']
    payload=dict(schema='cycle_edits_v1',source_model_sha256=config['warm_start']['model_sha256'],
        task_signatures={tid:make_env(config,tasks[tid]).task_signature for tid in task_ids},
        execution=config['execution'],environment=config['environment'],rewards=config['rewards'],
        reward_kind=config['reward_kind'],
        decision_mode=config['decision_mode'],action_mode=config['action_mode'],
        candidate_limit=options['candidate_limit'],iterations=options['iterations'],
        source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ('trajectory_refinement.py','environment.py','physics.py','rewards.py')})
    return hashlib.sha256(json.dumps(plain(payload),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def _verify_cached(config,tasks,task_ids,source,cache,key):
    if set(cache.get('source_routes',{}))!=set(task_ids) or set(cache.get('refined_routes',{}))!=set(task_ids):
        raise ValueError('refinement cache task set differs')
    results={}
    for tid in task_ids:
        if cache['source_routes'][tid]!=source[tid]['route']:raise ValueError('refinement cache source route differs')
        expected=cache['refined_routes'][tid]
        actual=execute_route(config,tasks[tid],expected['route'])
        if (not actual['success'] or actual['route']!=expected['route']
                or actual['elapsed']>source[tid]['elapsed']+TOLERANCE
                or actual['episode_return']<source[tid]['episode_return']-TOLERANCE):
            raise ValueError('refinement cache is not a complete improving trajectory')
        for field in ('steps','coverage','elapsed','episode_return'):
            if abs(actual[field]-expected[field])>TOLERANCE:raise ValueError('refinement cache score differs')
        results[tid]=actual
    stats=cache.get('generation_stats')
    if not isinstance(stats,dict) or set(stats)!=set(task_ids):raise ValueError('refinement cache generation costs missing')
    for row in stats.values():
        for field in ('candidate_evaluations','simulated_actions'):
            if type(row.get(field)) is not int or row[field]<0:raise ValueError('invalid refinement cache costs')
    return results,dict(enabled=True,cache_used=True,generation_key=key,generation_stats=stats,
        current_search_evaluations=0,cached_generation_wall_seconds=cache.get('generation_wall_seconds_total'),
        cache_verification_simulated_actions=sum(r['steps'] for r in results.values()))

def refine_training_routes(config,tasks,task_ids,source_routes):
    if set(source_routes)!=set(task_ids):raise ValueError('refinement source task set differs')
    source={tid:execute_route(config,tasks[tid],source_routes[tid]['route']) for tid in task_ids}
    if not all(row['success'] for row in source.values()):raise ValueError('complete refinement sources required')
    options=config.get('trajectory_refinement')
    if not options or not options['enabled']:
        return source,dict(enabled=False,cache_used=False,generation_stats={},current_search_evaluations=0)
    key=generation_key(config,tasks,task_ids);path=config.get('refinement_cache_path')
    if path and Path(path).is_file():
        cache=json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(cache,dict) or cache.get('schema')!='trajectory_refinement_cache_v1':
            raise ValueError('invalid refinement cache schema')
        if cache.get('generation_key')==key:return _verify_cached(config,tasks,task_ids,source,cache,key)
    results={};stats={}
    for tid in task_ids:
        results[tid],stats[tid]=refine_route(config,tasks[tid],source[tid]['route'],options['candidate_limit'],options['iterations'])
    return results,dict(enabled=True,cache_used=False,generation_key=key,generation_stats=stats,
        current_search_evaluations=sum(row['candidate_evaluations'] for row in stats.values()))
