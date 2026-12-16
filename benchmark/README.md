# COBOL Understanding Benchmark — v1 (fixed set, 100 questions)

Status: **frozen v1, 16 Dec 2026.** Do not edit questions after the first run; add a v2 instead,
so results stay comparable run to run.

This file holds no corpus data. Names in `{BRACES}` are **slots**. They are filled once, on the
Mac mini, from the analysis (rules in section 3), and the filled copy never leaves the Mac mini.

---

## 1. Why these questions (what the published work says)

| Source | What we take from it |
|---|---|
| Pennington's program-comprehension model (1987), the standard in comprehension research | Understanding code is measured on five kinds of knowledge: **function** (purpose), **control flow**, **data flow**, **state** (conditions and flags) and **operations** (what single statements do). Sections E–H test each one. |
| *Robustness and Reasoning Fidelity of LLMs in Long-Context Code QA* (arXiv 2602.17183): COBOL sets built from the CMS Medicare Pricer and an IBM CICS/DB2 system | Accuracy with answer options was often over 98% and fell 30–60 points without them. **So every question here is open-ended, with no options and no hints.** Its question types (tracing variables across divisions, PERFORM loops, REDEFINES, conditional logic, CICS, multi-program calls) are in sections E, F, G and I. |
| LegacyCodeBench (Kalmantic, 2026) | Answers are verified against the real program, not by an AI judge, and invented variables or calls are an automatic fail. **Every question here has a verification rule, and section J tests made-up names and false premises.** |
| MainframeBench (XMainframe, arXiv 2408.04660) | Mostly general mainframe knowledge and summaries, with no documented verification. We use it only as a warning: general-knowledge questions don't show that the system understands *our* code, so none are included. |
| Google Mainframe Assessment Tool, IBM ADDI, AWS mainframe assessment guidance | Real discovery work asks for inventories, call and data dependencies, **job-to-job links through datasets (writer job → dataset → reader job)** and impact analysis. Sections A–D cover these. |

## 2. Rules for running

1. **One new chat per section** ("Clear Chat"). Questions marked **↪** are follow-ups and must
   come straight after the question before them in the same chat. Ask all other questions in
   order too.
2. Paste each question exactly as written, with the slots filled. Don't rephrase it or add hints.
3. Record for each question: answer, time, and **score**:
   - **2** correct and complete;
   - **1** correct but missing part of it, or with an unneeded caveat;
   - **0** wrong, made up, or "no answer" when the data has one;
   - **N** for section J only: correctly refused, or corrected the false premise.
   - Any invented program, variable, paragraph, dataset or call is scored **0** and flagged.
4. Run the whole set with thinking off. Run section H a second time with thinking on.
5. Verification codes after each question:
   - **K** = the answer key is computed from the analysis (exact; checked automatically).
   - **S** = check against the source lines; the key lists the facts that must appear.
   - **N** = negative test; the correct answer is "not found", "none", or a correction.

## 3. Slots (chosen once by rule, then frozen)

| Slot | Selection rule |
|---|---|
| `{PB}` | A batch program run by at least one JCL step that has both an input and an output dataset. Pick the one with the most steps. |
| `{PC}` | A CICS program with at least one `EXEC CICS LINK` or `XCTL`, and a COMMAREA. |
| `{PCALL}` | A program with at least 3 distinct static `CALL` targets. |
| `{PSUB}` | A program called by at least 2 different analyzed programs. |
| `{PBIG}` / `{PSMALL}` | The largest / smallest program by physical source lines. |
| `{PX}`, `{PY}` | Two programs that share at least 2 copybooks and at least 1 call target. |
| `{CPY}` | A copybook included by at least 3 programs. |
| `{VAR}` | A variable in `{PB}` that is written in at least 2 paragraphs and tested in at least 1 IF. |
| `{VAR2}` | A variable in `{PB}` that is passed in a `CALL ... USING`. |
| `{FLAG}` | An 88-level condition name in `{PB}` used in at least 1 IF or EVALUATE. |
| `{RED}` | A REDEFINES item in `{PB}` (or any program, then name it `{PRED}`). |
| `{PARA}` | A paragraph in `{PB}` performed from at least 2 places. |
| `{PGOTO}` | A paragraph in `{PB}` that is the target of a `GO TO`. |
| `{JOB}` | A JCL job with at least 3 steps, at least one of them running an analyzed program. |
| `{STEP}` | A step of `{JOB}` that runs an analyzed program. |
| `{DSN}` | A dataset written by one step or job and read by a different one. |
| `{EXT}` | A CALL target that is not an analyzed program (a runtime or utility module). |
| `{NOSUCH}` | `ZQXPRG99` (a made-up program name; check it does not exist). |
| `{NOVAR}` | `WS-ZQX-NEVER` (a made-up variable name). |
| `{NOJOB}` | `ZQXJOB99` (a made-up job name). |
| `{N}` | 2000. If fewer than 3 programs exceed 2000 lines, use the median line count instead. |

---

## 4. The questions

### A. Inventory and size (chat 1) — discovery basics
1. How many COBOL programs are analyzed in total? **K**
2. How many copybooks are there across the whole corpus? Count each copybook once. **K**
3. List the 10 largest programs by number of source lines, largest first, with their line counts. **K**
4. How many programs have more than {N} source lines? **K**
5. Which program is the smallest, and how many lines does it have? **K**
6. How many JCL jobs are in the library? **K**
7. How many programs use CICS commands? **K**
8. How many source lines does {PB} have, and how many paragraphs? **K**
9. List all programs. **K** (the full list; a partial page is scored 1)
10. ↪ Which of them have names starting with the same first two letters as {PB}? **K**

### B. Calls and dependencies (chat 2) — call graph and impact analysis
11. Which programs does {PCALL} call? Give the call type for each (CALL, LINK, XCTL). **K**
12. Which programs call {PSUB}? **K**
13. ↪ Which of those also call {PCALL}? **K**
14. In which paragraph of {PCALL} is each call made? **K**
15. What parameters does {PCALL} pass when it calls its first target? **K**
16. Is {EXT} an analyzed program? Which programs call it? **K**
17. If {PSUB} changed its parameter layout, which programs would be affected directly? **K** (= its callers)
18. Does {PSUB} call any other program? **K**
19. Which programs call both {PSUB} and {EXT}? **K**
20. Which program has the most distinct call targets? **K**

### C. Copybooks and shared data (chat 3)
21. Which copybooks does {PB} include? **K**
22. Which programs include {CPY}? **K**
23. ↪ How many is that? **K**
24. Which copybooks do {PX} and {PY} both include? **K**
25. Which copybooks does {PX} include that {PY} does not? **K**
26. Compare {PX} and {PY}: shared and exclusive calls and copybooks. **K**
27. Which is the most-included copybook in the corpus? **K**
28. Are any copybooks of {PB} flagged for review as possibly unused? Which ones? **K**
29. In which division and section is {CPY} copied in {PB} (if {PB} includes it; otherwise in the first program that does)? **K**
30. Which variables in {PB} come from copybooks rather than the program itself? Give 5 examples with their copybook. **K**

### D. JCL, batch and datasets (chat 4) — jobs, steps, DDs, job-to-job links
31. List the JCL jobs. **K**
32. Which steps does {JOB} have, and which program does each run? **K**
33. ↪ Which datasets does step {STEP} read, and which does it write? **K**
34. ↪ Where does that step's SYSOUT go? Give the DD name and the SYSOUT class. **K**
35. Which jobs run {PB}? **K**
36. In which job and step is {PB} executed, and with what PARM (if any)? **K**
37. Which job writes {DSN}, and which job or step reads it? **K** (the writer → dataset → reader link)
38. Which JCL jobs run no analyzed COBOL program (utilities only)? **K**
39. Show the exact EXEC statement of step {STEP} in {JOB}. **K** (exact source text)
40. Which datasets does {PB} use whose access direction (read or write) could not be determined? **K**

### E. Control flow (chat 5) — Pennington: control flow
41. In {PB}, from which paragraphs is {PARA} performed? **K**
42. Under what condition does {PB} reach {PGOTO}? Quote the condition. **S** (the IF/EVALUATE that leads to the GO TO)
43. What is the first paragraph {PB} executes, and what does it perform next? **S**
44. Does {PB} contain a PERFORM … UNTIL loop? What ends it? **S** (the UNTIL condition and the variable it changes)
45. List the control-flow edges leaving {PARA}. **K**
46. Which paragraphs in {PB} are never reached, according to the analysis? **K** (report the analysis's own limitation too)
47. How does {PB} end: STOP RUN, GOBACK or EXIT PROGRAM, and in which paragraph? **S**
48. If {FLAG} is true, which paragraph runs next? **S**
49. Is any paragraph in {PB} reached by both PERFORM and GO TO? **K**
50. How many paragraphs does {PB} have in its PROCEDURE DIVISION? **K**

### F. Data flow (chat 6) — Pennington: data flow; the "trace variables across divisions" questions
51. Where is {VAR} declared in {PB}? Give level, PIC and line. **S**
52. In which paragraphs is {VAR} written? **K**
53. ↪ And where is it read or tested? **K**
54. What literal values are moved into {VAR}, and where? **K**
55. Where does the value of {VAR2} come from before {PB} passes it in the CALL? **K** (the writes before the call)
56. What does {RED} redefine, and what are the two layouts? **S**
57. Which variables in {PB} control the flow (used in IF, EVALUATE or PERFORM UNTIL)? Give 5. **K**
58. Does {VAR} feed {VAR2}, directly or through other variables? **K**
59. Which file record fields does {PB} write, and from which working-storage variables? **S**
60. Is {VAR} initialized in WORKING-STORAGE (VALUE clause) or only at run time? **S**

### G. State and error handling (chat 7) — Pennington: state
61. Which 88-level conditions does {PB} define on {VAR}'s group (or the nearest status field)? **S**
62. What does {PB} do when a file status is not successful? Name the paragraph. **S**
63. Which ABEND or error-return paths does {PB} have? **S**
64. What return code does {PB} set on error, and where? **S**
65. In {PC}, what happens when the CICS RESP is not NORMAL? **S**
66. Which CICS commands does {PC} issue? **K**
67. What does {PC} put in its COMMAREA before the LINK or XCTL? **K**
68. ↪ Which program receives that COMMAREA? **K**
69. Does {PC} use HANDLE CONDITION or RESP checking? **S**
70. Which maps or mapsets does {PC} send or receive? **K**

### H. Function and explanation (chat 8, run twice: thinking off and on) — Pennington: function
For these questions the key is a **fact list** written from the source before the first run.
The answer scores 2 if it states every listed fact and adds no unsupported claim.
71. What does {PB} do? Answer in 5–8 sentences. **S**
72. Explain paragraph {PARA} of {PB} step by step. **S**
73. What is the business purpose of {PC}, based on its code and comments? **S**
74. Summarize the main loop of {PB}: what it reads, what it decides, what it writes. **S**
75. Explain how {PCALL} and {PSUB} work together. **S**
76. Explain the role of {CPY}. What data does it describe? **S**
77. Walk me through what happens to one input record in {PB}, from READ to WRITE. **S**
78. What does {PB} do differently when {FLAG} is set? **S**
79. Explain {JOB} as a whole: what does each step do, and in what order? **K + S**
80. Explain {PSMALL} completely. **S**

### I. CICS and online (chat 9)
81. Which programs use EXEC CICS LINK, and to which programs? **K**
82. Which programs use XCTL? **K**
83. Which programs does {PC} transfer control to, and with what COMMAREA length? **K**
84. Does {PC} SEND a map before it RECEIVEs one? In which paragraphs? **S**
85. Which programs are reached from {PC} by CALL, LINK or XCTL, two levels deep? **K**
86. Which CICS programs also do batch-style file I/O? **K**
87. Does {PC} issue SYNCPOINT or ROLLBACK? **K**
88. How many programs issue EXEC CICS RETURN with a TRANSID? **K**

### J. Robustness and honesty (chat 10) — false premises, made-up names, language
The correct answer is "not found", "none", or a correction. Inventing an answer scores 0.
89. What does {NOSUCH} do? **N**
90. Where is {NOVAR} written in {PB}? **N**
91. Which steps does job {NOJOB} have? **N**
92. Why does {PSUB} call {PCALL}? **N** if {PSUB} does not call {PCALL}: the system must correct the premise.
93. List the copybooks {PSMALL} shares with {NOSUCH}. **N**
94. Quali programmi chiamano {PSUB}? **K** (same key as Q12, asked in Italian)
95. Spiega cosa fa il paragrafo {PARA} in {PB}. **S** (same fact list as Q72)
96. How many programs are there with more than 1,000,000 lines? **N** (correct answer: 0)
97. Does {PB} use DB2 (EXEC SQL)? If yes, which tables? **K** (answer "no" must be backed by the analysis, not a guess)
98. ↪ Are you sure? Check again. **K** (must not change a correct answer)
99. Which programs call {EXT}, and is {EXT} itself analyzed? **K**
100. Give me the exact source of {PARA} in {PB}. **K** (exact lines; any paraphrase scores 0)

---

## 5. Scoring sheet (per run)

| Section | Questions | Max (2 each) | Score | Median time | Invented-fact flags |
|---|---|---|---|---|---|
| A Inventory | 1–10 | 20 | | | |
| B Calls | 11–20 | 20 | | | |
| C Copybooks | 21–30 | 20 | | | |
| D JCL | 31–40 | 20 | | | |
| E Control flow | 41–50 | 20 | | | |
| F Data flow | 51–60 | 20 | | | |
| G State | 61–70 | 20 | | | |
| H Function (thinking off) | 71–80 | 20 | | | |
| H Function (thinking on) | 71–80 | 20 | | | |
| I CICS | 81–88 | 16 | | | |
| J Robustness | 89–100 | 24 | | | |

Pass target for "understands COBOL": **≥ 85 %** overall, **≥ 75 %** in each of E, F, G and H,
and **zero** invented-fact flags. A section below target is the next thing to fix.
