"""Play2Perfect-LEAP: their Play and PreciseAssembly tasks, ported to Genesis on Franka + LEAP.

Lane D of Play2Perfect-LEAP (branch ``p2p/port``). The task math is a line-by-line port of
``kushal2000/play2perfect`` @ f67ef45 (``isaacsimenvs/tasks/play/``, ``tasks/precise_assembly/``);
the robot and the objects come from the project's robot and tasks specs. Modules starting with an
underscore are helpers (the environment loader skips them); ``play`` and ``precise_assembly``
register ``p2p_play`` and ``p2p_precise_assembly``.
"""
