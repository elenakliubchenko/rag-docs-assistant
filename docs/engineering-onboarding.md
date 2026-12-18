---
title: Engineering onboarding
audience: engineering
owner: Platform team
updated: 2026-11-02
---

# Engineering onboarding

Welcome to Quillmark engineering. This page covers your first weeks; your onboarding buddy will help with everything else.

## Week one

- **Day 1:** laptop setup with IT, accounts (GitHub, AWS SSO, Sentry, Grafana), meet your buddy.
- **Day 2-3:** set up the local environment and run the app end to end.
- **Day 4-5:** ship a small change to production with your buddy. Every engineer deploys in their first week.

## Local environment

The main application is a TypeScript monorepo. You need Node.js 22, pnpm 9 and Docker Desktop. Clone the `quillmark/app` repository and run `pnpm setup:dev`, which starts Postgres and Redis in Docker and loads the seed data. The app runs at http://localhost:4000 with the test login from the README.

Never copy production data to your laptop. Use the seed data, or the anonymised staging snapshot if you need volume.

## Code review and deploys

All changes go through a pull request with at least **one approval** from a member of the owning team. Changes to billing, authentication or data exports need **two approvals**, one of them from a senior engineer.

The main branch deploys to staging automatically. Production deploys run from the deploy dashboard, Monday to Thursday, 09:00 to 16:00 CET. Friday deploys need approval from the engineering manager on call, except for fixes to an active incident.

## On-call

Engineers join the on-call rotation after **3 months**. A rotation is one week, Monday to Monday, with a primary and a secondary engineer. On-call pays €300 per week plus €50 for every page outside working hours. Read the incident response process before your first shift.

## Who to ask

Post questions in #eng-help. Platform questions go to the Platform team, and access requests go through the IT help desk.
