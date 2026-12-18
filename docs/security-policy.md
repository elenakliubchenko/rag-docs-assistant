---
title: Information security policy
audience: all
owner: Security team
updated: 2026-08-20
---

# Information security policy

These rules apply to everyone at Quillmark, including contractors. Breaking them on purpose can lead to disciplinary action. Making a mistake and reporting it quickly never will.

## Accounts and passwords

- Use the company password manager for every work password. Do not store passwords in browsers, notes or documents.
- Turn on two-factor authentication everywhere it is available. For Google Workspace, GitHub and AWS it is mandatory and enforced; use a hardware key or the authenticator app, not SMS.
- Never share your account with anyone, including colleagues covering for you. Ask IT for delegated access instead.

## Devices

Company laptops must have disk encryption, automatic updates and the endpoint protection agent on at all times; IT checks this remotely. Lock your screen whenever you step away. Personal devices may be used for Slack and email on mobile only, through the official apps, with a screen lock enabled.

A **lost or stolen device** must be reported to security@quillmark.example within **4 hours**, day or night. IT can wipe it remotely.

## Phishing and suspicious messages

If an email, message or call looks suspicious, do not click links or open attachments. Forward it to phishing@quillmark.example or post it in the #security Slack channel. Report it within **1 hour** if you already clicked a link or entered credentials, then change that password right away.

Quillmark will never ask you for your password, a 2FA code or a gift card purchase by email or chat.

## Data classification

| Class | Examples | Rules |
|---|---|---|
| Public | Website, published docs | No restrictions |
| Internal | Policies, roadmaps, most Slack | Share only inside Quillmark |
| Confidential | Customer data, contracts, salaries | Need-to-know access, never in personal tools |
| Restricted | Payment data, production secrets | Only in approved systems, access is logged |

Customer data must never be copied to personal devices, personal cloud storage, or AI tools that are not on the approved tools list in the intranet.

## Security incidents

A security incident is anything that may expose customer data or company systems: a leaked secret, a lost laptop, an account used by someone else. Report it in #security or to security@quillmark.example immediately. Engineers handling production incidents also follow the incident response process.
