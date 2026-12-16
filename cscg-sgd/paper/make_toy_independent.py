"""Draw learned maps and held-out predictions for the two symbolic rooms."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import make_toy as module
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/figures'
graphs={{'em':'tau','retuned_softmax':'softmax','ours_consolidated':'sgd+shrink'}[k]:g
        for k,g in json.loads((ROOT/'data/toy/graphs.json').read_text()).items()}

def draw_graph(ax,r,n_obs,palette,title):
    g=graphs[r['method']]
    xy=np.asarray(g['xy'])
    for a,b in g['edges']:
        (x0,y0),(x1,y1)=xy[a],xy[b]
        ax.plot([x0,x1],[y0,y1],color='0.6',lw=.3,zorder=1)
    ax.scatter(xy[:,0],xy[:,1],s=4,c=[palette[i//g['clones_per_observation']] for i in g['live_clone_ids']],lw=0,zorder=2)
    ax.set_aspect('equal')
    ax.axis('off')

SHORT = {'tau': 'EM', 'recipe': 'gradCSCG', 'recipe-square-x1': 'gradCSCG, our coords.', 'softmax-ours': 'Ours, softmax',
         'softmax': 'Ours, softmax, retuned', 'sgd': 'Ours', 'sgd+shrink': 'Ours + consolidation'}
FLOOR = 2e-5


def rooms():
    """The two rooms' observation grids (cell -> symbol), from the code that generates their walks."""
    from cogmap_repro.rooms import EMPTY_ROOM_OBSERVATIONS, ROOM_OBSERVATIONS
    return {'four_color': ROOM_OBSERVATIONS, 'empty_room': EMPTY_ROOM_OBSERVATIONS}


def draw_room(ax, grid, palette):
    """Cells colored by their symbol, in the observation colors of panels a-c."""
    ax.imshow(palette[grid], interpolation='nearest')
    h, w = grid.shape
    ax.set_xticks(np.arange(-.5, w), minor=True)
    ax.set_yticks(np.arange(-.5, h), minor=True)
    ax.grid(which='minor', color='white', lw=.4)
    ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
    for side in ax.spines.values():
        side.set_visible(False)


def figure(rows):
    fig=plt.figure(figsize=(7.0,1.56))
    grid=fig.add_gridspec(1,5,width_ratios=[1,1,1,.74,1.1],wspace=.08,top=.72,bottom=.22,left=.03,right=.99)
    rooms_grid=grid[0,4].subgridspec(1,2,wspace=.3)
    palette=plt.get_cmap('Set1')(np.arange(9))
    panels=[('tau','EM'),('softmax','Ours with softmax, retuned'),('sgd+shrink','Ours + consolidation')]
    labels=[]
    for i,(key,title) in enumerate(panels):
        ax=fig.add_subplot(grid[0,i])
        match=[r for r in rows if r['run_id']==graphs[key]['run_id']]
        draw_graph(ax,match[0],9,palette,title)
        slot=grid[0,i].get_position(fig)
        heading_x=(slot.x0+slot.x1)/2 + (.015 if key=='sgd+shrink' else 0)
        fig.text(heading_x,.95,f"{title}\n{int(match[0]['metrics']['active_states'])} active clones",
                 fontsize=6.5,ha='center',va='top')
        labels.append(fig.text(slot.x0-.03,.8,'abc'[i],fontsize=8,fontweight='bold',ha='left',va='top'))
    order=list(module.METHODS)[::-1]
    layouts=rooms()
    axes=[]
    for ti,task in enumerate(module.TASKS):
        ax=fig.add_subplot(rooms_grid[0,ti],sharex=axes[0] if axes else None)
        axes.append(ax)
        for y,key in enumerate(order):
            vals=[module.nll(r) for r in rows if r['task']==task and r['method']==key]
            assert len(vals)==10
            color=module.METHODS[key][1]
            ax.boxplot(vals,positions=[y],vert=False,widths=.62,showfliers=False,patch_artist=True,
                           medianprops=dict(color=color,lw=1.1),boxprops=dict(facecolor=(*to_rgb(color),.25),
                           edgecolor=color,lw=.6),whiskerprops=dict(color=color,lw=.6),capprops=dict(color=color,lw=.6))
            jitter=np.random.default_rng(y).uniform(-.2,.2,len(vals))
            ax.scatter(vals,y+jitter,s=2.5,color=color,lw=0,zorder=3)
        ax.axvline(FLOOR,color='.55',lw=.6,ls=':',zorder=0)
        ax.set_xscale('log')
        ax.set_ylim(-.6,len(order)-.4)
        ax.set_yticks(range(len(order)),[SHORT[k] for k in order] if ti==0 else [],fontsize=5.5)
        ax.tick_params(axis='x',labelsize=5.5,pad=1)
        ax.tick_params(axis='y',length=0,pad=2)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
        if ti:
            ax.spines['left'].set_visible(False)
        slot=ax.get_position()
        fig.text(slot.x0+slot.width/2,.985,module.TASKS[task].replace(' room',''),fontsize=6.5,ha='center',va='top')
        width=.16*1.56/7*8/6
        room=fig.add_axes((slot.x0+(slot.width-width)/2,.765,width,.16))
        draw_room(room,layouts[task],palette)
    axes[0].set_xlim(8e-6,.6)
    axes[0].set_xticks([1e-5,1e-3,1e-1])
    left,right=axes[0].get_position(),axes[1].get_position()
    fig.text((left.x0+right.x1)/2,.01,'held-out NLL (bits/obs) $\\downarrow$',fontsize=6.5,ha='center',va='bottom')
    labels.append(fig.text(grid[0,3].get_position(fig).x0-.005,.8,'d',fontsize=8,fontweight='bold',ha='left',va='top'))
    fig.savefig(OUT/'toy.pdf',bbox_inches='tight')
    fig.savefig(OUT/'toy.png',dpi=200,bbox_inches='tight')
    plt.close(fig)
