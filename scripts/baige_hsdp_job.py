"""Write the explicit-resource AIHC CLI job template; never submit a job."""
import argparse
import json
from pathlib import Path
import re
import shlex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'name', 'queue', 'image', 'command', 'gpu-resource',
                 'pfs-id', 'pfs-source', 'swift-bin', 'mode'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--gpus', type=int, required=True)
    parser.add_argument('--cpu-cores', type=int, required=True)
    parser.add_argument('--memory-gib', type=int, required=True)
    parser.add_argument('--shared-memory-gib', type=int, required=True)
    parser.add_argument('--pfs-l3-mount-point', default='')
    parser.add_argument('--env', action='append', default=[])
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,61}[a-z0-9]', args.name):
        parser.error('Job name must use 2–63 lowercase letters, digits or hyphens.')
    if args.gpus != 4 or min(args.cpu_cores, args.memory_gib, args.shared_memory_gib) <= 0:
        parser.error('HSDP requires exactly four GPUs and positive CPU/RAM quantities.')
    if args.shared_memory_gib > args.memory_gib:
        parser.error('Shared memory must fit within the job memory allocation.')
    envs = {'AIHC_JOB_NAME': args.name, 'BAIGE_SWIFT_BIN': args.swift_bin,
            'BAIGE_TRAIN_MODE': args.mode}
    for item in args.env:
        key, sep, value = item.partition('=')
        if not sep or not key:
            parser.error('Environment values must use NAME=value.')
        envs[key] = value
    datasource = dict(type='pfs', name=args.pfs_id, sourcePath=args.pfs_source,
                      mountPath='/mnt/pfs/pfs-yc2F4O/modelTeam',
                      options={'readOnly': False})
    if args.pfs_l3_mount_point:
        datasource.update(type='pfsl3', name='')
        datasource['options'].update(pfsL3InstanceId=args.pfs_id,
                                     pfsL3MountPoint=args.pfs_l3_mount_point)
    job = dict(name=args.name, queue=args.queue, jobFramework='pytorch',
               priority='normal', faultTolerance=False, datasources=[datasource],
               jobSpec=dict(
                   command='bash -c ' + shlex.quote(args.command), image=args.image,
                   replicas=1, enableRDMA=False, hostNetwork=False,
                   resources=[{'name': key, 'quantity': value} for key, value in (
                       (args.gpu_resource, args.gpus), ('cpu', args.cpu_cores),
                       ('memory', args.memory_gib), ('sharedMemory', args.shared_memory_gib))],
                   envs=[{'name': key, 'value': value} for key, value in envs.items()]))
    path = Path(args.repo).resolve() / 'tmp' / args.name / 'baige_job.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + '\n')
    print(path)


if __name__ == '__main__':
    main()
