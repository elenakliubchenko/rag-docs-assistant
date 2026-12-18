---
title: Incident response
audience: engineering
owner: Platform team
updated: 2026-10-15
---

# Incident response

## Severity levels

| Severity | What it means | First response |
|---|---|---|
| SEV1 | The product is down or customer data may be exposed | 15 minutes, any time |
| SEV2 | A major feature is broken for many customers (invoicing, payments, login) | 30 minutes, any time |
| SEV3 | A minor feature is broken or one customer is affected | Next working day |

If you are unsure, pick the higher severity. Downgrading later is cheap; reacting late is not.

## Declaring an incident

Anyone can declare an incident. Type `/incident new` in Slack, choose a severity and write one line on what is broken. The bot creates a channel and pages the primary on-call engineer. For SEV1, it also pages the engineering manager on call and the security team if data may be exposed.

## Roles

- **Incident lead:** the primary on-call engineer, unless they hand it over. Coordinates the work and decides on fixes and rollbacks.
- **Communications:** for SEV1 and SEV2, the support lead on duty updates the status page within 30 minutes and then at least every hour.
- **Scribe:** someone in the channel keeps a timeline of what happened and what was tried.

## Fixing first

Restore service first, find the root cause later. Rolling back the last deploy is always allowed without approval. Do not test fixes on production data.

## After the incident

Every SEV1 and SEV2 gets a written postmortem within **5 working days**, using the template in the engineering wiki. Postmortems are blameless: we look at systems and processes, not at who made a mistake. Action items get an owner and a due date, and are reviewed in the weekly engineering meeting until they are closed.
