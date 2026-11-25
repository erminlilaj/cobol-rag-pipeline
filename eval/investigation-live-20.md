# Investigation before-and-after evaluation

Paste the 20 lines in [the question set](questions/investigation-live-20.txt)
into a fresh chat. Questions 1–10 reproduce the 25 November baseline exactly.
Questions 11–20 cover a mix of paraphrases, formatting, filtered collections,
and additional source queries. Run the same model and corpus for both sides of
a comparison. Save the deployed commit, health output and Download + Debug
transcript for each run. Keep any warm-up turn out of the scores.

## Source checks

| # | Check against the cited evidence |
| --- | --- |
| 1 | The condition on `WTIPO-COMPET` jumps from `VALOR-RCPR-14XX-175X` to `VALOR-RCPR-14XX-175X-010`. Verify what is skipped in the origin and keep it separate from checks in the destination. |
| 2 | `MOVE 'PD2DF' TO WNOMEPGM` and `CALL WNOMEPGM USING WPD1DF` are both supported by PDHVAL11 source. |
| 3 | Cite at least one actual assignment with its enclosing conditions. A partial response should identify which program or item remains unverified. Check the year condition, `ELSE` scope and initial bypass. |
| 4 | Job and step `PDACQMIS` from the cited JCL EXEC. In the previous run the record identified `PDACQMIS.JCL` lines 29–30. |
| 5 | Zero recorded linked steps for PD1ER in the previous snapshot. The `known_jobs` count describes library coverage. |
| 6 | `WPD1AC` in `LINK-PD1AC`, with the actual CICS LINK statement. |
| 7 | Target program `PD1FS00` via CICS LINK from paragraph `LINK-PD1FS00`. |
| 8 | `PD0UTI01` via LINK and `PDPRED` via XCTL. Require provenance for both programs. |
| 9 | `DFHAID`, `DFHBMSCA`, `PDIABEND`, `PDRTWA2`, `PDRUTI01`, `PDSAVTW2`. Check that the cited result is an intersection and bears provenance for both programs. |
| 10 | `19` source-member records in the 25 November snapshot. A count-only page can return zero detail rows and still provide an exact total. |
| 11 | Same call-site facts as #2. Verify the exact statement and both source locations. |
| 12 | A source-backed example is the `6000420` condition for item `1752`: `95896` in 2020 and `95608` otherwise. The entry branch for competence type `D` skips the initial block. Other correctly cited examples are acceptable. |
| 13 | `DFHAID`, `DFHBMSCA`, `PDIABEND`, in that order. The result page and its citations should preserve both programs. |
| 14 | Previous answer key: `PD1VOCI`, `PD1FS00`, and `PXRSEMAF`. Score against the actual current call inventories. |
| 15 | In the 25 November snapshot the answer text should be exactly `19`. Evidence can appear separately in the trace or source panel. |
| 16 | The previous snapshot reported 144 known library jobs and 0 PD1ER-linked steps. These are distinct facts with different scopes. |
| 17 | The raw EXEC targets `PGM=PDACQMIS` and the raw PARM contains `&ANNO,&MESE`. Require separate resolved values only when the invocation confirms them. |
| 18 | In both programs the paragraph is `LINK-PD0UTI01` and the invocation is CICS LINK. The previous evidence located it at PDB305 line 592 and PDCBVC lines 775–776. |
| 19 | `PXCSEMAF-AREA` from `READ-TAB-SEMAF` in the previous source snapshot. Verify the actual COBOL CALL USING. |
| 20 | The prior answer key records `LINKAGE SECTION` in both programs. Verify the two COPY locations against the current source. |

For each question, record **correct**, **correct but partial**, **incorrect**,
**unanswered**, or **unverified**. Use evidence checks to score fact accuracy
even when the system labels an answer accepted. Record server duration and
provider-reported tokens separately. A missing provider token report stays
unknown. The 20 offline collection questions in
`tests/test_investigation_exact_delivery.py` use synthetic evidence and
controlled model replies. They exercise the executor and validation without
measuring live model quality.
