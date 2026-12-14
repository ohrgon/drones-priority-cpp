#!/usr/bin/env python3
"""Read this package's status only; never create files or signal processes."""
import json
from datetime import datetime
from pathlib import Path

PACKAGE=Path(__file__).resolve().parent
OUT=PACKAGE.parent/'exp_SELECTORS_CPU_v2'

def read(name):
    try:return json.loads((OUT/name).read_text(encoding='utf-8-sig'))
    except FileNotFoundError:return {}

def local_time(value):
    if not value:return '미기록'
    try:
        from zoneinfo import ZoneInfo
        return datetime.fromisoformat(value.replace('Z','+00:00')).astimezone(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST')
    except (ValueError,KeyError):return value

status=read('status.json');plan=read('launch_plan.json')
if not status:
    print('실행 상태가 아직 없습니다. START_WHEN_IDLE_CPU.sh 실행 전이거나 사전 점검 중입니다.')
else:
    print('상태:',status.get('state','미기록'))
    print('갱신:',local_time(status.get('updated_at')))
    print('단계:',status.get('phase') or '단계 없음')
    print('현재 단계 지도:',str(status.get('completed_maps_phase',0))+'/'+str(status.get('n_maps_phase','?')))
    print('기존 표 재현:',status.get('reference_gate_state','미시작'),
          str(status.get('completed_gate_routes',0))+'/16 경로')
    print('지도·마스크 조합:',str(status.get('completed_maps_total',0))+'/'+str(status.get('expected_maps_total',2800)),
          '(고유 지도 1,400개)')
    print('Raw+Refined를 마친 경로:',str(status.get('completed_routes_total',0))+'/'+str(status.get('expected_routes_total',19600)))
    print('저장된 단계 행:',str(status.get('completed_stage_rows',0))+'/'+str(status.get('expected_stage_rows',39200)))
    print('완료 단계:',', '.join(status.get('completed_phases',[])) or '없음')
    if status.get('current_policy'):print('규칙:',status['current_policy'],'/ 반복 seed:',status.get('current_rule_seed'),
                                         '/ 처리:',status.get('current_stage'))
    if status.get('cpu_reason'):print('CPU 확인:',status['cpu_reason'])
    if status.get('error'):print('오류:',status.get('error_type',''),status['error'])
pid=plan.get('pid');alive=False
if pid:
    try:
        args=(Path('/proc')/str(int(pid))/'cmdline').read_bytes().decode(errors='replace').split('\0')
        alive=(str(PACKAGE/'launch_mask_only.py') in args and '--supervise' in args and plan.get('launch_id') in args)
    except (OSError,ValueError):pass
print('이 평가 프로세스:',('실행 중, PID '+str(pid)) if alive else '실행 중인 일치 프로세스 없음')
if status.get('state') not in (None,'completed','stopped') and not alive:
    print('상태 파일은 실행/대기로 남아 있으나 해당 프로세스가 없습니다. 아래 로그의 마지막 내용을 보존하세요.')
print('CPU 1스레드 / GPU 사용 없음')
print('결과 ZIP:',OUT/'NEXT_UPLOAD.zip', '(있음)' if (OUT/'NEXT_UPLOAD.zip').is_file() else '(아직 없음)')
if plan.get('console'):print('로그:',plan['console'])
