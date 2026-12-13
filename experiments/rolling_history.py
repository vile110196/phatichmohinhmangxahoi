"""Exact latest-K Train history maintained after each complete timestamp group."""
import numpy as np


class RollingTrainHistory:
    def __init__(self,n_nodes,k,arrays):
        self.k=int(k);self.arrays=arrays;self.next_train=0
        self.neighbors=np.zeros((n_nodes,k),np.int32)
        self.timestamps=np.zeros((n_nodes,k),np.int64)
        self.behaviors=np.zeros((n_nodes,k),np.uint8)
        self.event_ids=np.zeros((n_nodes,k),np.int64)
        self.count=np.zeros(n_nodes,np.uint8)

    def append(self,start,end,user_offset):
        if start!=self.next_train or end<=start:raise ValueError('History must consume each Train row once in order')
        a=self.arrays;u=np.asarray(a['user_index'][start:end],dtype=np.int64)
        i=np.asarray(a['item_index'][start:end],dtype=np.int64)+user_offset
        nodes=np.concatenate([u,i]);other=np.concatenate([i,u]);events=np.tile(np.arange(start,end),2)
        order=np.lexsort((events,nodes));sorted_nodes=nodes[order]
        stops=np.r_[np.flatnonzero(sorted_nodes[1:]!=sorted_nodes[:-1])+1,len(nodes)]
        begins=np.r_[0,stops[:-1]];unique=sorted_nodes[stops-1]
        pos=stops[:,None]-np.arange(self.k,0,-1);is_new=pos>=begins[:,None]
        old_col=np.clip(self.k+pos-begins[:,None],0,self.k-1)
        event_pos=order[np.clip(pos,0,len(order)-1)]
        src=events[event_pos];rows=unique[:,None]
        self.neighbors[unique]=np.where(is_new,other[event_pos],self.neighbors[rows,old_col])
        self.timestamps[unique]=np.where(is_new,a['timestamp'][src],self.timestamps[rows,old_col])
        self.behaviors[unique]=np.where(is_new,a['behavior_id'][src],self.behaviors[rows,old_col])
        self.event_ids[unique]=np.where(is_new,src,self.event_ids[rows,old_col])
        self.count[unique]=np.minimum(self.k,self.count[unique].astype(np.int64)+stops-begins)
        self.next_train=end

    def replay_to(self,end,user_offset,chunk=100000):
        for start in range(self.next_train,int(end),chunk):self.append(start,min(start+chunk,int(end)),user_offset)

    def fetch(self,nodes,t,k):
        if k!=self.k:raise ValueError('Rolling history K mismatch')
        nodes=np.asarray(nodes,dtype=np.int64)
        if np.any(nodes<0) or np.any(nodes>=len(self.count)):raise ValueError('History node bounds')
        mask=np.arange(self.k)[None,:]>=self.k-self.count[nodes,None]
        ts=self.timestamps[nodes]
        if np.any(ts[mask]>=t):raise ValueError('Same-time/future history')
        return {'neighbor':self.neighbors[nodes],'timestamp':ts,'behavior_id':self.behaviors[nodes],
            'event_id':self.event_ids[nodes],'mask':mask}
