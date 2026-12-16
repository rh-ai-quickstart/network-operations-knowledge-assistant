# Runbook: Vendor TAC Engagement

- **Domain:** Escalation & Vendor Coordination
- **ID:** RB-ESC-002
- **Version:** 1.5
- **Last reviewed:** 2026-09-15

## Purpose

Engage a vendor's technical assistance center (TAC) for equipment faults
that pass the vendor engagement criteria, with the correct severity and
evidence attached on the first contact.

## When to open a TAC case

- Hardware fault confirmed or suspected by field inspection
- Repeat failure of the same unit 2+ times in 30 days (see RB-ESC-001)
- Software defect suspected (crash logs, error codes matching known-bug
  patterns)
- Vendor-delivered component (O-RU, router line card, rectifier) out of
  spares — TAC case starts the emergency parts path

## Severity assignment

- **Severity 1 (S1):** Service-affecting, no workaround, VIP site, or
  1000+ affected subscribers. Vendor 24x7 response, hourly updates.
- **Severity 2 (S2):** Service-affecting with workaround, or non-VIP
  degraded service. Vendor response within 4 business hours.
- **Severity 3 (S3):** Non-service-affecting defect. Vendor response
  within 2 business days.

Severity is set by the NOC engineer and may be raised (never lowered)
by the duty manager.

## Procedure

1. **Collect evidence before opening.** Attach: alarm history export,
   unit serial number and firmware/software version, site ID, field
   inspection notes, and (for suspected software defects) the crash or
   error logs. Incomplete cases are bounced by TAC and lose response
   time.
2. **Open the case.** Use the vendor portal with the support contract ID
   from the vendor contacts sheet. Reference the internal incident ticket
   number in the case title.
3. **Link the records.** Record the vendor case number in the internal
   ticket and set the ticket's `vendor_pending` state.
4. **First response.** TAC first response should arrive per severity SLA.
   If it does not, chase via the account's escalation contact after
   SLA + 1 hour (S1: +30 minutes).
5. **Track to closure.** Vendor RMA or patch delivery updates go into the
   internal ticket weekly. Close the vendor case only when the internal
   incident is resolved and verified.
6. **Post-mortem for S1.** Every S1 case requires a written summary
   (root cause, fix, prevention) attached to the incident before closure.

## Escalation within the vendor

- S1 without first response in 1 hour → duty manager engages the vendor
  account manager.
- Any case stalled 3 business days → account manager + procurement
  review of support contract compliance.

## References

- RB-ESC-001 (BTS failure escalation criteria)
- Vendor contacts sheet (internal link)
