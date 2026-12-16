# SOP-101: Password and MFA Reset

## Scope
Use for a user's forgotten password, account lockout, or MFA challenge failure.

## L1 checks
1. Confirm the requester using the organization's approved identity-verification process. Never ask for a password or one-time code.
2. Check whether the account is locked, disabled, or subject to a sign-in risk policy.
3. For a forgotten password, direct the user to the approved self-service password reset portal.
4. For MFA trouble, verify device time synchronization and that the user selected the currently registered authenticator method.
5. Do not bypass MFA or reset authentication factors without required identity proofing and authorization.

## Escalation
Escalate suspected account compromise, repeated MFA failures, unknown registered devices, or failed identity verification to the identity/security team.
