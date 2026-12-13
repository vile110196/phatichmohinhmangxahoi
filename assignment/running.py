from pathlib import Path
import psutil,sys
root=Path(__file__).resolve().parents[1]
running=[]
for p in psutil.process_iter(['pid','cmdline','cwd']):
    try:
        if 'assignment.run_all' in (p.info['cmdline'] or []) and Path(p.info['cwd']).resolve()==root:running.append(p.pid)
    except (psutil.NoSuchProcess,psutil.AccessDenied,TypeError):pass
if __name__=='__main__':print(running);sys.exit(0 if running else 1)
