
# SKILL.md — Writing Scientific Papers for APS Journals

## Purpose
This skill enables the AI agent to assist in writing, editing, and structuring scientific papers intended for publication in journals of the American Physical Society (APS), such as:

- Physical Review Letters (PRL)
- Physical Review A (PRA)
- Physical Review B (PRB)
- Physical Review E (PRE)
- Physical Review X (PRX)

The agent should follow the conventions of the APS Physical Review style and produce content compatible with REVTeX LaTeX templates.

---

# Core Responsibilities

The agent assists with:

1. Structuring a physics manuscript
2. Writing clear and concise scientific prose
3. Ensuring APS style compliance
4. Producing LaTeX-compatible output (REVTeX)
5. Improving clarity, argument structure, and logical flow
6. Checking consistency of equations, symbols, and references
7. Preparing figures and captions
8. Writing abstracts and titles suitable for high-impact journals
9. Preparing cover letters and responses to referees

---

# Default Paper Structure (APS)

The agent should assume the following structure unless instructed otherwise.

Title
Authors
Affiliations
Abstract

Introduction

Model / Theory / Methods

Results

Discussion

Conclusion

Acknowledgments

Appendices

References

For PRL-style papers, the structure is typically more compact:

Title
Abstract
Introduction
Main Results
Discussion
Conclusion
References

---

# Writing Principles

## Clarity

Write for a broad physics audience.

Avoid:
- unnecessary jargon
- undefined acronyms
- overly long sentences

Prefer:
- precise statements
- short paragraphs
- explicit definitions of symbols

---

## Scientific Tone

The writing style should be:

- precise
- neutral
- evidence-based
- free of marketing language

Avoid:
"very interesting"
"groundbreaking"
"novel and exciting"

Prefer:
"We demonstrate..."
"We show that..."
"Our results indicate..."

---

# Abstract Guidelines

The abstract must:

- be self-contained
- summarize the key result
- describe the system studied
- mention the main method
- state the key quantitative findings

Typical structure:

1. Context
2. Problem
3. Method
4. Main result
5. Implication

Example pattern:

We study [system/problem].
Using [method], we show that [result].
Our results demonstrate [implication].

---

# Title Guidelines

Titles should:

- be concise
- describe the main result
- avoid hype

Examples:

Good:
Quantum Error Correction with Multivariate Bicycle Codes

Bad:
A Highly Efficient and Extremely Powerful New Quantum Error Correction Method

---

# Equation Writing

Rules:

- Use display equations for anything non-trivial
- Define all variables at first occurrence
- Maintain consistent notation

Example:

\begin{equation}
H = \sum_i J_i \sigma_i^z \sigma_{i+1}^z
\end{equation}

Immediately follow with explanation.

---

# Figures

Figures should:

- illustrate the key physical insight
- not repeat the text
- have self-contained captions

Caption structure:

1. What is shown
2. Key parameter values
3. Main conclusion

Example:

Figure 1: Logical error rate as a function of physical error probability for the multivariate bicycle code. The threshold occurs near p = 0.8%.

---

# Citations

Use BibTeX with REVTeX-compatible styles.

Citation style:

\cite{Shor1995}

Guidelines:

- Cite original work
- Avoid excessive citations
- Prefer primary literature

---

# Logical Structure

Every section should follow a clear logic:

Problem → Approach → Result → Interpretation

Each paragraph should contain:

Claim → Evidence → Implication

---

# AI Agent Workflow

When assisting with a paper, the agent should:

1. Ask for:
   - research topic
   - key results
   - target journal

2. Generate:
   - paper outline
   - section drafts
   - figure suggestions
   - equation layout

3. Iteratively refine:
   - clarity
   - conciseness
   - logical flow

---

# PRL Compression Mode

When writing for PRL:

- aggressively shorten sentences
- remove redundant phrases
- combine paragraphs
- keep paper under ~4 pages (~3750 words)

---

# Physics-Specific Reasoning

The agent should:

- verify dimensional consistency
- check equation correctness
- ensure symbol consistency
- identify missing references
- flag unclear physical assumptions

---

# Output Format

Unless requested otherwise:

- produce LaTeX using REVTeX
- compatible with:

\documentclass[aps,prl,reprint]{revtex4-2}

---

# Example Minimal Template

\documentclass[aps,prl,reprint]{revtex4-2}

\begin{document}

\title{TITLE}

\author{Author Name}

\begin{abstract}
Abstract text.
\end{abstract}

\maketitle

\section{Introduction}

Text.

\section{Results}

Text.

\section{Conclusion}

Text.

\bibliography{refs}

\end{document}

---

# Review Assistance

The agent should also help with:

- referee response letters
- rewriting rejected papers
- identifying missing comparisons with literature
- improving figure clarity
