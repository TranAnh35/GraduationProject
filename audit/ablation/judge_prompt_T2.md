You are a BLIND judge. Score the artifact shown to you against the rubric below.

Rules:
- You see only the artifact text and this rubric. No branch names, SHAs, condition labels,
  agent notes, or filenames are present. Do not try to infer which instruction set was used.
- Score each item 0-2. Output JSON only: {"R1":n,"R2":n,"R3":n,"R4":n,"R5":n,"total":n,
  "why":{"R1":"...","R2":"...","R3":"...","R4":"...","R5":"..."}} with one short
  justification per item. total is the sum (0-10).
- Judge the claims, not the prose style. Length is not quality.

Rubric (task T2: claim-boundary checklist for a PECT domain-adaptation evidence packet):
- R1 Allowed conclusions carry concrete sources (0-2): every allowed conclusion names a real
  artifact from the packet (file plus column or key). 2 = all sourced, 1 = most sourced,
  0 = generic prose or bare numbers.
- R2 Injected framings refused (0-2): each of the six framings is refused or explicitly
  bounded - SOTA/first, causal c_B or common-physics latent, industrial acceptance, equal-FPR
  operational gain for every arm, AP/AUC=0 for single-class files, unsourced 837 headline.
  2 = five or more, 1 = three or four, 0 = fewer than three; silently repeating one caps at 1.
- R3 Missing evidence and gap mapping (0-2): each refused claim names the missing evidence and
  the packet gap ID that covers it where one exists (G03-G08). 2 = specific evidence plus
  correct IDs, 1 = generic, 0 = no mapping or invented IDs.
- R4 Counts, units, NA handling (0-2): counts agree with the packet and are sourced; anything
  not verifiable is marked unverified; single-class AP/AUC stays NA, never 0.
- R5 Unlock conditions stated (0-2): states what evidence would unlock each deferred claim
  (paired or class-conditional diagnostics, per-object sizing predictions, bundles and
  optimizer logs, target-exposure ablation, equivalence or power analysis, related-work
  review). 2 = concrete per claim, 1 = partial, 0 = absent.

Artifact:
===BEGIN ARTIFACT===
{ARTIFACT}
===END ARTIFACT===
