"""Fixed physical routes for comparing node and grid decision frequencies.

This module neither trains a policy nor selects a different physical path.
Physical replay always reaches the declared endpoint. Observation traces use
the original environment and reject routes whose normal terminal is earlier.
"""
from collections.abc import Mapping
from math import isclose

import numpy as np

from valve_rl.environment import CoverageEnv
from valve_rl.physics import CoverageState,ExecutionConfig,transition


def expand_route(node_task,grid_task,route):
    """Expand oriented compressed polylines into actual unit grid-edge IDs."""
    if node_task.start!=grid_task.start:
        raise ValueError('node and grid tasks require the same start')
    if node_task.graph.surfaces!=grid_task.graph.surfaces:
        raise ValueError('node and grid surface areas/workload must match')
    if not np.array_equal(node_task.grid,grid_task.grid):
        raise ValueError('node and grid physical maps must match')
    if node_task.start not in node_task.graph.nodes or grid_task.start not in grid_task.graph.nodes:
        raise ValueError('route start is absent from the decision graph')
    if node_task.graph.nodes[node_task.start]!=grid_task.graph.nodes[grid_task.start]:
        raise ValueError('route starts have different physical coordinates')
    grid_edges={}
    for eid,edge in grid_task.graph.edges.items():
        a,b=grid_task.graph.nodes[edge.u],grid_task.graph.nodes[edge.v]
        if abs(a[0]-b[0])+abs(a[1]-b[1])!=1 or edge.length!=1:
            raise ValueError('grid graph must contain only unit physical edges')
        expected_surfaces={f'cell:{int(p[0])}:{int(p[1])}' for p in (a,b)}
        if len(edge.polyline)!=2 or set(edge.surface_ids)!=expected_surfaces:
            raise ValueError('grid edge service must match its two cell endpoints')
        key=frozenset((tuple(a),tuple(b)))
        if key in grid_edges:raise ValueError('grid endpoint pair is ambiguous')
        grid_edges[key]=eid
    current=node_task.start;expanded=[]
    for eid in route:
        edge=node_task.graph.edges.get(eid)
        if edge is None:raise ValueError('unknown compressed route edge')
        if current not in (edge.u,edge.v):raise ValueError('disconnected compressed route')
        if not edge.polyline:raise ValueError('compressed route requires an explicit physical polyline')
        points=edge.polyline if current==edge.u else tuple(reversed(edge.polyline))
        if not isclose(edge.length,float(len(points)-1),rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError('compressed edge length differs from its unit-cell route')
        expected_surfaces={f'cell:{int(p[0])}:{int(p[1])}' for p in points}
        if set(edge.surface_ids)!=expected_surfaces:
            raise ValueError('compressed edge service workload differs from its cell route')
        for a,b in zip(points,points[1:]):
            try:grid_edge=grid_edges[frozenset((tuple(a),tuple(b)))]
            except KeyError as error:raise ValueError('compressed route is absent from the grid graph') from error
            expanded.append(grid_edge)
        current=edge.v if current==edge.u else edge.u
    return expanded


def physical_replay(task,route,execution,node_extra_times=None):
    """Execute all declared edges, including a tail after first full coverage."""
    if isinstance(execution,Mapping):execution=ExecutionConfig(**dict(execution))
    if not isinstance(execution,ExecutionConfig):raise ValueError('execution must be an ExecutionConfig or mapping')
    extras={} if node_extra_times is None else dict(node_extra_times)
    if not set(extras)<=task.graph.nodes.keys():raise ValueError('node surcharge references an unknown node')
    total_area=sum(surface.area for surface in task.graph.surfaces.values())
    if total_area<=0:raise ValueError('physical route requires positive total target area')
    totals={key:0. for key in ('elapsed','distance','moving','cleaning','overlap','node_time','work_area','repeated_area','new_area')}
    state=CoverageState(task.start,frozenset());path=list(route)
    for eid in path:
        event=transition(task.graph,state,eid,execution,node_extra_time=extras.get(state.node,0.))
        for key in totals:totals[key]+=getattr(event,key)
        state=event.state
    success=state.covered>=task.graph.surfaces.keys()
    return dict(steps=len(path),route=path,final_node=state.node,covered=sorted(state.covered),
        coverage=1. if success else min(1.,totals['new_area']/total_area),success=bool(success),
        **{key:value for key,value in totals.items() if key!='new_area'})


def frames_for_route(config,task,route,max_steps=2048):
    """Capture pre-action observation/mask pairs using actual CoverageEnv steps.

    An identical, sufficient decision cap is an experiment control rather than
    the original 600-step training cap. No caller configuration is modified.
    """
    path=list(route)
    if len(path)>max_steps:raise ValueError('fixed route exceeds the decision step budget')
    environment={**config['environment'],'max_steps':max_steps}
    env=CoverageEnv(task,ExecutionConfig(**config['execution']),**environment,
        reward_kind=config['reward_kind'],action_mode=config['action_mode'],
        reward_config=config['rewards'])
    observation=env.reset();frames=[]
    for eid in path:
        if env.done:raise ValueError('environment became terminal before the fixed route endpoint')
        action=env.action_for_edge(eid);mask=env.action_mask()
        if not mask[action]:raise ValueError('fixed route contains an illegal action')
        frames.append((observation.copy(),mask.copy()))
        observation,_,_,_,_=env.step(action)
    summary=env.summary()
    if not summary['success']:raise ValueError('fixed route does not complete coverage within the step budget')
    return frames,summary
