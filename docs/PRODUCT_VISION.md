# Product Vision

## Purpose

Plant Energy Modeler helps an industrial engineer turn process historian data into understandable energy baseline models for Measurement & Verification.

The first use case is whole-mill electrical consumption measured around PI tag `JIW-TOT-9000`, modeled from production and process variables.

## Primary user

The primary user is Fred, an electrical and reliability engineer who understands the plant and can judge whether variables, filters, and coefficient signs make physical sense.

The product should amplify that process knowledge rather than replace it with opaque automation.

## Core job to be done

> Given a table containing timestamps, mill power or energy, and process variables, quickly prepare a trustworthy modeling dataset, build OLS and PLS candidates, inspect their behavior, compare them on later data, and save the work.

## P0 success

The prototype is successful when it is useful for real model discovery, even if data is still exported manually from PI and even if formal M&V savings reporting remains external.

P0 is not judged by installer polish, enterprise architecture, or the number of statistical methods.

## Long-term possibility

The same core may later support:

- frozen official baselines and complete run manifests;
- reporting-period savings, CUSUM, and FSU;
- PCA/PLS visual exploration similar in spirit to NRCan EXPLORE;
- direct PI Web API extraction;
- a hardened desktop or web interface;
- professional release, recovery, documentation, and security processes.

These possibilities remain optional. The prototype is allowed to remain the final useful tool.

## Product principles

1. Correct energy and time semantics before sophisticated modeling.
2. OLS and PLS compared fairly, not chosen by ideology.
3. Engineer-controlled variables and filters before automated search.
4. Later-period performance displayed beside in-sample fit.
5. Saved projects understandable as normal files.
6. Small modules and direct code over framework-like abstraction.
7. No formal compliance claim beyond what sources and stakeholder decisions support.
