"""Artificial suite/process tests only; no server or New900 performance data."""
from pathlib import Path
import json,os,shutil,signal,subprocess,sys,tempfile,time,unittest,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import export_routes as E
import handoff_v1 as H
from unittest import mock
from process_identity import process_info
from final_gate import lock_free

def install_old(root,buggy=False):
    d=root/H.OLD_PACKAGE
    fixture=Path(__file__).parent/'fixtures/corrected_v1_package.zip'
    with zipfile.ZipFile(fixture) as z:
        for name in z.namelist():
            parts=Path(name).parts
            if not parts or parts[0]!=H.OLD_PACKAGE or '..' in parts:raise AssertionError('Unsafe fixture member.')
        z.extractall(root)
    if buggy:
        p=d/'export_routes.py';t=p.read_text()
        start=t.index("    seed=firstnum(row,'train_seed');rule=firstnum(row,'rule_run_seed','seed')")
        end=t.index('\n    ',t.index("        return rule_family.title()+'-rule:'+str(policy),'',int(rule or 0)",start)+1)
        t=t[:start]+"    seed=firstnum(row,'train_seed');rule=firstnum(row,'rule_run_seed')\n    if policy:\n        return family.title()+'-rule:'+str(policy),'',int(rule or 0)"+t[end:]
        p.write_text(t)
        m=E.read(d/'PACKAGE_SHA256.json');m['files']['export_routes.py']=E.sha(p);E.write(d/'PACKAGE_SHA256.json',m)
    return d


def start_old(root):
    c=[sys.executable,'-B',str(root/H.OLD_PACKAGE/'launch_export.py'),'--root',str(root)]
    r=subprocess.run(c,capture_output=True,text=True,timeout=10)
    if r.returncode:raise AssertionError(r.stdout+r.stderr)
    status=root/H.OLD_OUT/'status.json'
    for _ in range(200):
        if status.is_file() and E.read(status).get('state')=='waiting_dependencies':break
        time.sleep(.02)
    return E.read(root/H.OLD_OUT/'launch.json')['pid']


def cleanup(pid):
    if not pid:return
    info=process_info(pid)
    if info and info['state']!='Z' and any(a.endswith('/export_routes.py') for a in info['cmdline']):
        os.kill(pid,signal.SIGCONT);os.kill(pid,signal.SIGTERM)
        for _ in range(200):
            now=process_info(pid)
            if not now or now['state']=='Z':return
            time.sleep(.02)


class TestHandoff(unittest.TestCase):
    def test_no_old_queue_does_not_require_signals(self):
        with tempfile.TemporaryDirectory() as td:
            r=H.inspect_old(Path(td));self.assertEqual(r['state'],'no_old_queue')
            self.assertTrue(H.require_start_allowed(Path(td)))
    def test_runtime_allowlist_distinguishes_both_versions(self):
        for buggy in (False,True):
            with tempfile.TemporaryDirectory() as td:
                root=Path(td);install_old(root,buggy)
                v=H.installed_v1(root)
                self.assertEqual(v['labels_fixed'],not buggy)
                self.assertFalse(v['old_archive_sha256_verified'])
    def test_tampered_runtime_is_refused_even_with_self_updated_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);d=install_old(root);p=d/'final_gate.py';p.write_text(p.read_text()+'\n# artificial change\n')
            m=E.read(d/'PACKAGE_SHA256.json');m['files']['final_gate.py']=E.sha(p);E.write(d/'PACKAGE_SHA256.json',m)
            r=H.inspect_old(root);self.assertEqual(r['state'],'blocked');self.assertFalse(r['handoff_eligible'])
    def test_live_waiter_check_only_and_duplicate_start_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);install_old(root);pid=None
            try:
                pid=start_old(root);r=H.inspect_old(root)
                self.assertEqual(r['state'],'handoff_available',r);self.assertTrue(r['installed']['labels_fixed'])
                self.assertEqual(r['process_signals_sent'],0)
                self.assertEqual(process_info(pid)['start_ticks'],r['old_pid_start_ticks'])
                with self.assertRaises(RuntimeError):H.require_start_allowed(root)
                self.assertFalse((root/E.OUT/'launch.json').exists())
            finally:cleanup(pid)
    def test_snapshot_started_refuses_handoff_and_leaves_process_alive(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);install_old(root);pid=None
            try:
                pid=start_old(root);(root/H.OLD_OUT/'snapshot_artificial').mkdir()
                r=H.inspect_old(root);self.assertEqual(r['state'],'blocked');self.assertIn('snapshot',r['reason'])
                self.assertIsNotNone(process_info(pid));self.assertEqual(r['process_signals_sent'],0)
            finally:cleanup(pid)
    def test_wrong_pid_or_check_hash_cannot_signal(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);install_old(root);pid=None
            try:
                pid=start_old(root);H.run_check(root)
                with self.assertRaises(RuntimeError):H.handoff(root,pid+1,E.sha(root/E.OUT/'HANDOFF_CHECK.json'),start=False)
                with self.assertRaises(RuntimeError):H.handoff(root,pid,'0'*64,start=False)
                self.assertIsNotNone(process_info(pid));self.assertFalse((root/E.OUT/'HANDOFF_COMPLETE.json').exists())
            finally:cleanup(pid)
    def test_failure_after_freeze_always_resumes_exact_process(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);install_old(root);pid=None
            try:
                pid=start_old(root);H.run_check(root);original=H.inspect_old;calls=[]
                def changing(r):
                    calls.append(True)
                    if len(calls)==2:return dict(state='blocked',handoff_eligible=False,reason='artificial transition to exporting')
                    return original(r)
                with mock.patch.object(H,'inspect_old',side_effect=changing):
                    with self.assertRaisesRegex(RuntimeError,'transition'):
                        H.handoff(root,pid,E.sha(root/E.OUT/'HANDOFF_CHECK.json'),start=False)
                for _ in range(100):
                    if process_info(pid)['state'] not in ('T','t'):break
                    time.sleep(.02)
                self.assertNotIn(process_info(pid)['state'],('T','t','Z'))
                self.assertFalse((root/E.OUT/'HANDOFF_COMPLETE.json').exists())
                self.assertFalse(lock_free(root/H.OLD_OUT/'.queue.lock'))
            finally:cleanup(pid)
    def test_second_old_package_process_refuses_handoff(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);install_old(root);pid=None;other=None
            try:
                pid=start_old(root)
                other=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)',str(root/H.OLD_PACKAGE/'export_routes.py')])
                r=H.inspect_old(root);self.assertEqual(r['state'],'blocked');self.assertFalse(r['handoff_eligible'])
                self.assertIsNone(other.poll());self.assertIsNotNone(process_info(pid))
            finally:
                cleanup(pid)
                if other:other.terminate();other.wait(timeout=5)
    def test_exact_waiter_handoff_preserves_old_files_and_starts_new_queue(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);old=install_old(root,True);pid=newpid=None
            unrelated=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
            try:
                pid=start_old(root);r=H.run_check(root);self.assertTrue(r['handoff_eligible'],r)
                before={str(p.relative_to(root)):E.sha(p) for b in (old,root/H.OLD_OUT) for p in b.rglob('*') if p.is_file()}
                H.handoff(root,pid,E.sha(root/E.OUT/'HANDOFF_CHECK.json'))
                receipt=E.read(root/E.OUT/'HANDOFF_COMPLETE.json')
                self.assertEqual(receipt['old_pid'],pid);self.assertEqual(receipt['old_files_written'],0)
                self.assertEqual(receipt['other_processes_signalled'],0);self.assertFalse(receipt['labels_were_fixed'])
                self.assertTrue(H.verify_handoff_receipt(root));self.assertTrue(all(lock_free(root/H.OLD_OUT/n) for n in H.LOCKS))
                self.assertEqual(before,{str(p.relative_to(root)):E.sha(p) for b in (old,root/H.OLD_OUT) for p in b.rglob('*') if p.is_file()})
                self.assertIsNone(unrelated.poll())
                newpid=E.read(root/E.OUT/'launch.json')['pid'];self.assertNotEqual(newpid,pid)
                for _ in range(200):
                    if E.read(root/E.OUT/'status.json').get('state')=='waiting_dependencies':break
                    time.sleep(.02)
                self.assertEqual(E.read(root/E.OUT/'status.json')['state'],'waiting_dependencies')
            finally:
                cleanup(pid);cleanup(newpid);unrelated.terminate();unrelated.wait(timeout=5)


if __name__=='__main__':unittest.main()
