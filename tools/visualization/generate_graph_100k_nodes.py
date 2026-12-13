"""Draw the Taobao User–Item overview or a close-up using real Train pairs.

Input: outputs/04_graph_temporal/lightgcn/train_user_item_pairs.parquet
Columns required: user_index, item_index (unique Train pairs).
Requires: duckdb, pandas, numpy, matplotlib.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import duckdb
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-pairs', required=True, help='Path to train_user_item_pairs.parquet')
    ap.add_argument('--output-dir', default='graph_100k_output')
    ap.add_argument('--n-users', type=int, default=50000)
    ap.add_argument('--n-items', type=int, default=50000)
    ap.add_argument('--max-edges', type=int, default=18000, help='Max actual Train edges drawn/exported')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--closeup-style', action='store_true', help='Use larger nodes and more visible edges for a close-up')
    args = ap.parse_args()
    src=Path(args.train_pairs).resolve()
    if not src.is_file():
        raise FileNotFoundError(f'Không tìm thấy file Train pair: {src}')
    if args.n_users <= 0 or args.n_items <= 0 or args.max_edges <= 0:
        raise ValueError('n-users, n-items và max-edges phải lớn hơn 0')
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    sql_path=str(src).replace("'", "''")
    rel=f"read_parquet('{sql_path}')"
    con=duckdb.connect()
    cols={r[0] for r in con.execute(f'DESCRIBE SELECT * FROM {rel}').fetchall()}
    needed={'user_index','item_index'}
    if not needed.issubset(cols):
        raise ValueError(f'Parquet cần có các cột {sorted(needed)}; hiện có {sorted(cols)}')

    # Chọn 50.000 user và 50.000 item có bậc cao nhất trên Train.
    users=con.execute(f'''SELECT user_index, COUNT(*) AS train_degree
        FROM {rel} GROUP BY user_index
        ORDER BY train_degree DESC, user_index LIMIT {args.n_users}''').df()
    items=con.execute(f'''SELECT item_index, COUNT(*) AS train_degree
        FROM {rel} GROUP BY item_index
        ORDER BY train_degree DESC, item_index LIMIT {args.n_items}''').df()
    if len(users) != args.n_users or len(items) != args.n_items:
        raise ValueError(f'Không đủ node Train: tìm thấy {len(users)} user và {len(items)} item.')
    con.register('selected_users', users[['user_index']])
    con.register('selected_items', items[['item_index']])

    induced_count=int(con.execute(f'''SELECT COUNT(*) FROM {rel} e
        INNER JOIN selected_users u USING(user_index)
        INNER JOIN selected_items i USING(item_index)''').fetchone()[0])
    edges=con.execute(f'''SELECT DISTINCT e.user_index, e.item_index FROM {rel} e
        INNER JOIN selected_users u USING(user_index)
        INNER JOIN selected_items i USING(item_index)
        ORDER BY hash(e.user_index, e.item_index)
        LIMIT {args.max_edges}''').df()
    con.close()
    if edges.empty:
        raise ValueError('Không có cạnh Train giữa hai nhóm node được chọn.')

    # Layout hai phía, giữ toàn bộ node được chọn; mỗi cạnh vẽ đều có trong Train.
    rng=np.random.default_rng(args.seed)
    users=users.reset_index(drop=True); items=items.reset_index(drop=True)
    users['x']=0.12+rng.normal(0,0.025,len(users)); users['y']=np.linspace(0.02,0.98,len(users))
    items['x']=0.88+rng.normal(0,0.025,len(items)); items['y']=np.linspace(0.02,0.98,len(items))
    umap=users.set_index('user_index')[['x','y']]
    imap=items.set_index('item_index')[['x','y']]
    ex=edges['user_index'].map(umap.x).to_numpy(); ey=edges['user_index'].map(umap.y).to_numpy()
    ix=edges['item_index'].map(imap.x).to_numpy(); iy=edges['item_index'].map(imap.y).to_numpy()
    seg=np.stack([np.column_stack([ex,ey]),np.column_stack([ix,iy])],axis=1)

    edge_width, edge_alpha, node_size = (.38, .30, 10) if args.closeup_style else (.12, .075, 1.05)
    figsize = (14, 11) if args.closeup_style else (17, 11)
    title = ('CẬN CẢNH ĐỒ THỊ HAI PHÍA TỪ CẠNH TRAIN THẬT' if args.closeup_style
             else 'ĐỒ THỊ USER–ITEM THỰC TỪ TẬP TRAIN')
    fig=plt.figure(figsize=figsize,facecolor='white')
    ax=fig.add_axes([.035,.09,.93,.77])
    ax.add_collection(LineCollection(seg,colors='#526b83',linewidths=edge_width,alpha=edge_alpha,zorder=1,rasterized=True))
    ax.scatter(users.x,users.y,s=node_size,c='#2f75b5',alpha=.9,linewidths=0,zorder=2,rasterized=True,label=f'User nodes: {len(users):,}')
    ax.scatter(items.x,items.y,s=node_size,c='#20a387',alpha=.9,linewidths=0,zorder=2,rasterized=True,label=f'Item nodes: {len(items):,}')
    ax.text(.12,1.015,'USER',transform=ax.transAxes,ha='center',va='bottom',fontsize=14,fontweight='bold',color='#2f75b5')
    ax.text(.88,1.015,'ITEM',transform=ax.transAxes,ha='center',va='bottom',fontsize=14,fontweight='bold',color='#168873')
    ax.set_xlim(0,1); ax.set_ylim(-.02,1.06); ax.axis('off')
    fig.suptitle(title,y=.975,fontsize=21,fontweight='bold',color='#17365d')
    fig.text(.5,.925,f'{len(users)+len(items):,} node cụ thể  |  {len(users):,} user + {len(items):,} item  |  {len(edges):,} cạnh Train được vẽ từ {induced_count:,} cạnh giữa nhóm node đã chọn',ha='center',fontsize=10.5,color='#4c6075')
    fig.text(.5,.025,'Các nút được chọn theo bậc Train cao nhất. Hình chỉ vẽ một phần các cạnh Train giữa những nút đã chọn.',ha='center',fontsize=9,color='#566b80')
    image_file = f'Do_thi_User_Item_{len(users) + len(items)}_node.png'
    fig.savefig(out/image_file,dpi=300,bbox_inches='tight')
    plt.close(fig)

    user_file = f'nodes_user_{len(users)}.csv'
    item_file = f'nodes_item_{len(items)}.csv'
    users[['user_index','train_degree']].assign(node_type='user').to_csv(out/user_file,index=False)
    items[['item_index','train_degree']].assign(node_type='item').to_csv(out/item_file,index=False)
    edges.to_csv(out/'edges_drawn_actual_train.csv',index=False)
    audit={'source_file':str(src),'selection':'Top-degree active nodes from Train','n_users':len(users),'n_items':len(items),'n_nodes':len(users)+len(items),'induced_train_edges':induced_count,'edges_drawn_and_exported':len(edges),'edge_cap':args.max_edges,'seed':args.seed,'synthetic_edges':False,'outputs':[image_file,user_file,item_file,'edges_drawn_actual_train.csv']}
    (out/'graph_100k_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
