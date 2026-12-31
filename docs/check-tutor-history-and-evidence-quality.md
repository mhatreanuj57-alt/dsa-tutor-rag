# Check tutor history and evidence quality

## Keep conversations separate

Ask a unique question in Python and switch to Java without clearing the history.

Verify the Python conversation remains available on return and does not appear as a Java exchange.

## Inspect exported JSON

Use a synthetic question containing quotes and a newline. Export the conversation and parse the file as JSON.

Compare the decoded string with the original to detect escaping problems.

## Trace a missing citation

Search the indexed source for an unusual phrase from a retrieved passage.

If the phrase exists only in a stale copy, check the index build date before revising prompts.

## Test unsupported questions

Ask for an algorithm absent from a deliberately small fixture.

Distinguish general model knowledge from claims attributed to the supplied notes. Flag invented source references.

## Compare repeated retrieval

Repeat a query against an unchanged index and record the ordered source identifiers.

Compare retrieval order independently of generated prose so text variation does not mask indexing regressions.
