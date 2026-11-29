# SaaSFrame — Full-stack web product

[Back to portfolio](../README.md) · [Product website](https://saasframe.shop)

**Status:** Launched.  
**Stack:** Wasp, React, Node.js, Prisma, PostgreSQL, Resend, Dodo Payments, Oracle Cloud.

## Product problem

SaaSFrame is a starter product intended to reduce repetitive setup work for developers creating SaaS applications, including account management and payment integration.

## Work and capabilities

- Built and configured a full-stack application with email authentication and a relational database.
- Integrated payment workflows in Dodo test mode; worked on webhook handling and idempotency.
- Worked on protected digital-product delivery.
- Deployed the application and API using cloud infrastructure and configured email delivery and DNS.

## Engineering considerations

Authentication and payment workflows require explicit server-side checks and safe handling of failure states. Separating the user interface from sensitive authorization and payment processing helps keep trust boundaries clear. Webhook retries and duplicate events are important scenarios to account for.

## Evidence and boundaries

The product was launched and the application/API were deployed. Payment testing is not represented as verified live revenue, and comprehensive production role-based access control is not claimed. The public product website is linked above; commercial source code is not included.
