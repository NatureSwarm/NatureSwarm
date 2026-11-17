"""TextEnv: a synthetic, automatically scored team task in natural language (distributed evidence synthesis).

Pre-registered in registrations/prereg_text_task.md. cases.py generates the cases, the documents and their layout over
a ring of agents from a seed and holds the ground-truth solver; team.py builds the prompts of the five organizations,
reads the replies and scores them.
"""
