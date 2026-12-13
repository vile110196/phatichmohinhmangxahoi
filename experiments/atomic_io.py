"""Retry transient Windows sharing violations without weakening atomic replacement."""
import os,time


def replace(source,destination):
    for attempt in range(40):
        try:return os.replace(source,destination)
        except PermissionError:
            if attempt==39:raise
            time.sleep(min(.02*(attempt+1),.2))
