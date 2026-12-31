# Evaluate retrieval across programming languages

## Create a small retrieval fixture

Index three local notes explaining binary search, each with a distinct language marker.

Keep a table of marker, filename and language to compare against returned sources.

## Isolate Python results

Select Python and ask for the binary search example from the fixture.

Look for the Python marker and record any Java or C++ source that crosses the filter.

## Check Java retrieval

Select Java and ask how the midpoint is computed.

Compare the returned snippet to the Java fixture, including integer division behavior.

## Check C++ symbol retrieval

Ask about a distinctive C++ identifier present in only one indexed note.

Verify the cited passage contains that identifier and the correct file extension.

## Compare all-language ranking

Repeat the same conceptual query in all-language mode.

Record the first relevant rank per language. A single top answer does not establish balanced retrieval.
