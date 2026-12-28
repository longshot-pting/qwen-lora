import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from training_exclusions import (build_index,materialize,pin,read,write,digest,
    refresh_v6_protocol,FILTER_BLOCK,PIN_BLOCK,V6_BLOCK)


def line(row):
    return json.dumps(row,ensure_ascii=False)+'\n'


class TrainingExclusionTest(unittest.TestCase):
    def test_hashed_images_padded_copies_and_counts_are_excluded_without_text_matching(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';dataset=data/'hashed';dataset.mkdir(parents=True)
            registry,index=root/'rules.json',root/'index.json'
            write(registry,{'episodes':[{'episode_raw_id':42}]})
            metas=[dict(episode_raw_id=e,split='train') for e in (1,42,42)]
            samples=[dict(images=[f'/hash/{x}.jpg'],messages=[{'content':text}])
                     for x,text in [('keep','Text mentions episode 42'),('window','window'),('count','count')]]
            (dataset/'manifest.jsonl').write_text(''.join(map(line,metas)))
            (dataset/'train.jsonl').write_text(''.join(map(line,samples)))
            (dataset/'train_4gpu.jsonl').write_text(''.join(map(line,samples+[samples[1]])))
            (dataset/'val.jsonl').write_text(line(samples[1]))
            original={p.name:digest(p) for p in dataset.iterdir()}
            build_index(data,registry,index)
            target,report=materialize(dataset/'train_4gpu.jsonl',registry,index)
            self.assertEqual(report['removed_rows'],{42:3})
            self.assertEqual(report['training_rows'],4)
            self.assertEqual([json.loads(s) for s in target.read_text().splitlines()],[samples[0]]*4)
            self.assertEqual(original,{p.name:digest(p) for p in dataset.iterdir() if p.is_file()})
            cached,_=materialize(dataset/'train_4gpu.jsonl',registry,index)
            self.assertEqual(target,cached)
            pin(target,root/'run',registry,index)
            self.assertEqual(digest(target),digest(root/'run/training_exclusion_snapshot/train.jsonl'))
            target.write_text(line(samples[1]))
            with self.assertRaises(ValueError):materialize(dataset/'train_4gpu.jsonl',registry,index)

    def test_native_descriptor_and_direct_episode_path_are_recognized(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            registry,index=root/'rules.json',root/'index.json'
            write(registry,{'episodes':[{'episode_raw_id':42}]})
            descriptor=root/'abc.clip.json';write(descriptor,{'episode_raw_id':42})
            samples=[dict(videos=[str(descriptor)]),dict(images=['/root/episodes/42/images/a.jpg']),
                     dict(images=['/root/episodes/142/images/a.jpg'])]
            source=data/'train.jsonl';source.write_text(''.join(map(line,samples)))
            build_index(data,registry,index)
            target,report=materialize(source,registry,index)
            self.assertEqual(report['removed_rows'],{42:2})
            self.assertEqual(json.loads(target.read_text()),samples[-1])

    def test_identical_exports_keep_separate_source_manifests(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            registry,index=root/'rules.json',root/'index.json'
            write(registry,{'episodes':[{'episode_raw_id':42}]})
            build_index(data,registry,index)
            sources=[data/'train.jsonl',data/'episode_train.jsonl']
            for source in sources:source.write_text(line({'episode_raw_id':1,'images':['/a.jpg']}))
            results=[materialize(s,registry,index) for s in sources]
            self.assertNotEqual(results[0][0].parent,results[1][0].parent)
            for source,(target,report) in zip(sources,results):
                self.assertEqual(report['source'],str(source))
                self.assertEqual(target.read_bytes(),source.read_bytes())

    def test_changed_registry_or_changed_manifest_cannot_silently_restore_samples(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'data'/'version';dataset.mkdir(parents=True)
            registry,index=root/'rules.json',root/'index.json'
            write(registry,{'episodes':[{'episode_raw_id':42}]})
            (dataset/'manifest.jsonl').write_text(line({'episode_raw_id':1,'split':'train'}))
            (dataset/'train.jsonl').write_text(line({'images':['/hashed/a.jpg']}))
            build_index(root/'data',registry,index)
            (dataset/'manifest.jsonl').write_text(line({'episode_raw_id':42,'split':'train'}))
            with self.assertRaises(ValueError):materialize(dataset/'train.jsonl',registry,index)
            build_index(root/'data',registry,index)
            write(registry,{'episodes':[{'episode_raw_id':43}]})
            with self.assertRaises(ValueError):materialize(dataset/'train.jsonl',registry,index)

    def test_v6_refresh_preserves_frozen_contract_and_rejects_unrelated_launcher_changes(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'data';dataset.mkdir();(root/'scripts').mkdir()
            launcher=root/'scripts/train.sh';launcher.write_text('original launcher\n')
            frozen=dict(protocol='window_checks_v1',owner='qwen',sources={'scripts/train.sh':digest(launcher),'prompt':'fixed'})
            write(dataset/'prompt_contract.json',frozen)
            (dataset/'train.jsonl').write_text(line({'images':['/hashed/a.jpg']}))
            write(dataset/'summary.json',dict(dataset_sha256={n:digest(dataset/n) for n in ('prompt_contract.json','train.jsonl')}))
            before={p.name:digest(p) for p in dataset.iterdir()}
            launcher.write_text(FILTER_BLOCK+'original launcher\n'+PIN_BLOCK+V6_BLOCK)
            current=dict(frozen,sources=dict(frozen['sources'],**{'scripts/train.sh':digest(launcher)}))
            with patch('v6_dataset.contract',return_value=current):
                revised=refresh_v6_protocol(dataset,root)
                self.assertNotEqual(revised,dataset)
                self.assertEqual(read(revised/'prompt_contract.json'),current)
                self.assertEqual(read(dataset/'prompt_contract.json'),frozen)
                self.assertEqual(before,{p.name:digest(p) for p in dataset.iterdir() if p.is_file()})
                self.assertEqual((revised/'train.jsonl').read_bytes(),(dataset/'train.jsonl').read_bytes())
                launcher.write_text(launcher.read_text()+'unrelated optimizer change\n')
                with self.assertRaises(ValueError):refresh_v6_protocol(dataset,root)


if __name__=='__main__':unittest.main()
