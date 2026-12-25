"""Read actual container constraints once per launch; no training or monitoring loop."""
import os,json,math
from pathlib import Path
def value(p):
    try:return Path(p).read_text().strip()
    except OSError:return ''
def resources():
    visible=os.cpu_count() or 1
    affinity=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else visible
    quotas=[];memlimits=[]
    # Common cgroup v2/v1 root and the current process subtree.
    roots=[Path('/sys/fs/cgroup')]
    for line in value('/proc/self/cgroup').splitlines():
        parts=line.split(':',2)
        if len(parts)==3:
            branch=parts[2].lstrip('/')
            roots.append(Path('/sys/fs/cgroup')/branch)
            for controller in parts[1].split(','):
                if controller:roots.append(Path('/sys/fs/cgroup')/controller/branch)
    for root in roots:
        for directory in [root]+[p for p in root.parents if str(p).startswith('/sys/fs/cgroup')]:
            fields=value(directory/'cpu.max').split()
            if len(fields)==2 and fields[0]!='max':quotas.append(int(fields[0])/int(fields[1]))
            for base in [directory,directory/'cpu']:
                quota=value(base/'cpu.cfs_quota_us');period=value(base/'cpu.cfs_period_us')
                if quota and period and int(quota)>0:quotas.append(int(quota)/int(period))
            for rel in ['memory.max','memory.limit_in_bytes','memory/memory.limit_in_bytes']:
                limit=value(directory/rel)
                if limit.isdigit() and int(limit)<2**60:memlimits.append(int(limit))
    meminfo={line.split(':')[0]:int(line.split()[1])*1024 for line in value('/proc/meminfo').splitlines() if len(line.split())>=2 and line.split()[1].isdigit()}
    if meminfo.get('MemAvailable'):memlimits.append(meminfo['MemAvailable'])
    effective=min([visible,affinity]+quotas);memory=min(memlimits) if memlimits else None
    workers=max(1,min(16,int(max(1,effective-2)//2),int(max(2*1024**3,(memory or 12*1024**3)-4*1024**3)//(2*1024**3))))
    return {'visible_logical_cpus':visible,'affinity_cpus':affinity,'cpu_quotas':sorted(set(quotas)),'effective_cpus':effective,
      'available_memory_or_cgroup_limit_GiB':memory/1024**3 if memory else None,'recommended_cpu_workers':workers,
      'threads_per_cpu_worker':2,'recommended_gpu_workers':0,'policy':'reserve two CPU cores, at most16 CPU workers, two threads and at least2GiB per worker; CPU only; no GPU or TabPFN checkpoint required'}
def recommended_cpu_workers():return resources()['recommended_cpu_workers']
if __name__=='__main__':print(json.dumps(resources(),ensure_ascii=False,indent=2))
