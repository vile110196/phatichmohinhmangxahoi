"""Verify snapshot and temporal EDA on synthetic data before full Taobao run."""
import tempfile
import unittest
from pathlib import Path
import duckdb
import pandas as pd
from tools.cdtn_temporal_eda import run as eda
from tools.cdtn_snapshots import run as snapshots

class TestCDTN(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/'train'; source.mkdir()
            frame=pd.DataFrame({
                'user_id':[1,1,1,1,2,2],
                'item_id':[10,10,11,12,10,11],
                'timestamp':[0,60,60,120,0,21600],
                'behavior':['pv','cart','fav','buy','pv','buy']})
            con=duckdb.connect()
            con.register('fixture',frame)
            con.execute("COPY fixture TO ? (FORMAT PARQUET)",[str(source/'part_0001.parquet')])
            eda(source,root/'eda')
            transitions=pd.read_csv(root/'eda'/'behavior_transition.csv')
            self.assertEqual(int(transitions.transitions.sum()),1)
            self.assertEqual(transitions.iloc[0].prev_behavior,'pv')
            self.assertEqual(transitions.iloc[0].behavior,'buy')
            snapshots(source,root/'snapshots')
            for h in (6,12,24):
                path=root/'snapshots'/f'{h}h'/'edges.parquet'
                rows=con.read_parquet(str(path)).df()
                self.assertEqual(len(rows),len(frame))
                self.assertTrue((rows.timestamp>=rows.snapshot_start).all())
                self.assertTrue((rows.timestamp<rows.snapshot_start+h*3600).all())
                self.assertTrue(((rows.snapshot_start+28800)%(h*3600)==0).all())
            con.close()

if __name__=='__main__':
    unittest.main()
