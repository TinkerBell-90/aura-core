from aura_core.heartbeat.models import annotation_prefix, catch_up_seconds, command_stem, stable_task_id
from aura_core.heartbeat.parser import parse_heartbeat, parse_text

SAMPLE = """
# Title

## Every 5 minutes
- [ ] `echo a` -- [local] [timeout:30] first
- [x] `python3 /opt/jobs/backup.py --full` -- [tokens] [depends:echo] second

## Every 2 hours
- [ ] `echo hourly` -- hourly task

## Daily at 08:05
- [ ] `echo daily` -- [id:my-daily] daily task

## Weekly on Friday at 17:45
- [ ] `echo weekly` -- weekly task
"""


def test_schedules_and_annotations():
  tasks = parse_text(SAMPLE)
  assert not tasks.errors
  by = {t.command: t for t in tasks}
  a = by["echo a"]
  assert (a.schedule_type, a.interval_seconds, a.timeout, a.local, a.uses_tokens) == ("interval", 300, 30, True, False)
  b = by["python3 /opt/jobs/backup.py --full"]
  assert b.uses_tokens and b.depends_on == "echo" and b.timeout == 120
  assert by["echo hourly"].interval_seconds == 7200
  d = by["echo daily"]
  assert (d.schedule_type, d.daily_hour, d.daily_minute, d.task_id) == ("daily", 8, 5, "my-daily")
  w = by["echo weekly"]
  assert (w.schedule_type, w.weekly_day, w.daily_hour, w.daily_minute) == ("weekly", 4, 17, 45)


def test_annotations_only_count_before_the_prose():
  assert annotation_prefix("[local] [timeout:5] hello [tokens]") == "[local] [timeout:5] "
  task = parse_text("## Every 1 hour\n- [ ] `echo x` -- runs and mentions [tokens] in prose\n")[0]
  assert not task.uses_tokens


def test_catch_up_window_per_schedule_type_and_annotation():
  tasks = parse_text("""## Every 15 minutes
- [ ] `echo a` -- x
- [ ] `echo b` -- [catchup:3600] y
## Daily at 08:30
- [ ] `echo c` -- x
- [ ] `echo d` -- [catchup:300] y
## Weekly on monday at 07:00
- [ ] `echo e` -- x
""")
  assert not tasks.errors
  assert [catch_up_seconds(t) for t in tasks] == [600, 3600, 10800, 300, 10800]


def test_bad_catch_up_is_reported_and_keeps_the_default():
  tasks = parse_text("""## Every 1 hour
- [ ] `echo a` -- [catchup:0] x
- [ ] `echo b` -- [catchup:86401] x
- [ ] `echo c` -- [catchup:soon] x
- [ ] `echo d` -- [catchup:86400] x
""")
  assert [t.command for t in tasks] == ["echo a", "echo b", "echo c", "echo d"]
  assert [catch_up_seconds(t) for t in tasks] == [600, 600, 600, 86400]
  assert len(tasks.errors) == 3 and all("invalid catch-up window" in e for e in tasks.errors)


def test_bad_input_is_reported_not_raised():
  text = """
## Every 0 minutes
- [ ] `echo zero` -- never scheduled

## Daily at 25:00
- [ ] `echo late` -- bad hour

## Every banana
- [ ] `echo fruit` -- unknown heading

## On event: deploy
- [ ] `echo event` -- unsupported here

## Every 1 hour
- [ ] `echo no-separator` missing the double dash
- [ ] `echo ok` -- fine
- [ ] `echo self` -- [depends:echo] depends on itself
"""
  tasks = parse_text(text)
  assert [t.command for t in tasks] == ["echo ok"]
  joined = "\n".join(tasks.errors)
  for needle in ("invalid interval", "invalid time", "unknown schedule heading",
                 "event schedules", "missing ` -- `", "self-dependency"):
    assert needle in joined, needle


def test_event_names_with_dashes_dots_or_spaces_get_the_event_message():
  for name in ("deploy-done", "file.changed", "deploy done"):
    errors = parse_text(f"## On event: {name}\n- [ ] `echo x` -- y\n").errors
    assert any("event schedules" in e for e in errors), (name, errors)
    assert not any("unknown schedule heading" in e for e in errors), (name, errors)


def test_task_before_any_heading_and_after_a_plain_heading():
  tasks = parse_text("- [ ] `echo orphan` -- nope\n## Every 1 hour\n## Notes\n- [ ] `echo x` -- nope\n")
  assert len(tasks) == 0 and len(tasks.errors) == 2


def test_disabled_task_syntax_is_silent():
  tasks = parse_text("## Every 1 hour\n- [ ] ~~`echo off`~~ -- disabled on purpose\n")
  assert len(tasks) == 0 and not tasks.errors


def test_duplicate_commands_get_distinct_ids():
  tasks = parse_text("## Every 1 hour\n- [ ] `echo a` -- one\n## Daily at 01:00\n- [ ] `echo a` -- two\n")
  assert len({t.task_id for t in tasks}) == 2


def test_missing_file(tmp_path):
  tasks = parse_heartbeat(tmp_path / "nope.md")
  assert len(tasks) == 0 and tasks.errors


def test_command_stem_and_ids_are_stable():
  assert command_stem("python3 /x/backup.py --full") == "backup"
  assert command_stem("python -m pkg.mod --x") == "mod"
  assert command_stem("bash -c 'echo hi'") == "bash"
  assert command_stem("echo hi") == "echo"
  assert command_stem("") == "task"
  # a leading assignment is not the program, and its value must not reach the id
  assert command_stem("PGPASSWORD=s3cr3t psql -c 'select 1'") == "psql"
  assert command_stem("A=1 env B=2 python3 /x/job.py") == "job"
  assert command_stem("A=1") == "task"
  assert "s3cr3t" not in stable_task_id("PGPASSWORD=s3cr3t psql")
  assert stable_task_id("echo hi") == stable_task_id("echo hi") != stable_task_id("echo ho")


def test_bundled_example_parses_cleanly():
  from pathlib import Path

  example = Path(__file__).resolve().parent.parent / "examples" / "HEARTBEAT.md"
  tasks = parse_heartbeat(example)
  assert not tasks.errors and len(tasks) == 7


def test_dependency_without_target_is_reported():
  tasks = parse_text("""## Every 5 minutes
- [ ] `python3 /x/backup.py` -- x
- [ ] `python3 /x/report.py` -- [depends:backup] stem ok
- [ ] `python3 /x/sync.py` -- [depends:nothing-like-this] missing
""")
  assert len(tasks) == 3  # still scheduled: the runner gates it, the file author is told
  assert [e for e in tasks.errors if "dependency target not found" in e] == [
    "dependency target not found: [depends:nothing-like-this] in python3 /x/sync.py"]


def test_timeout_zero_and_bad_suffix_are_refused_with_default_kept():
  for bad in ("[timeout:0]", "[timeout:abc]", "[timeout:30s]", "[timeout:]", "[timeout:-5]"):
    tasks = parse_text(f"## Every 1 hour\n- [ ] `echo a` -- {bad} x\n")
    assert len(tasks) == 1 and tasks[0].timeout == 120, bad
    assert any("invalid timeout" in e for e in tasks.errors), bad
  ok = parse_text("## Every 1 hour\n- [ ] `echo a` -- [timeout:45] x\n")
  assert ok[0].timeout == 45 and not ok.errors


def test_suffixed_duplicate_id_never_collides_with_a_hand_written_id():
  text = ("## Every 1 hour\n- [ ] `echo a` -- [id:x] one\n- [ ] `echo b` -- [id:x] two\n- [ ] `echo c` -- [id:x-2] three\n"
          "- [ ] `echo d` -- [id:x] four\n")
  ids = [t.task_id for t in parse_text(text)]
  assert len(ids) == len(set(ids)) == 4 and ids[0] == "x" and ids[2] == "x-2"


def test_invalid_id_is_reported_and_the_stable_id_kept():
  tasks = parse_text("## Every 1 hour\n- [ ] `echo a` -- [id:foo bar] x\n- [ ] `echo b` -- [id:] y\n- [ ] `echo c` -- [id:ok-1.2_x] z\n")
  assert [t.task_id for t in tasks][2] == "ok-1.2_x"
  assert tasks[0].task_id == stable_task_id("echo a") and tasks[1].task_id == stable_task_id("echo b")
  assert sum("invalid id" in e for e in tasks.errors) == 2
