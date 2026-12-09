---
title: Deployment Guide
topic: operations
---

# Deployment

## Production Checklist

Before deploying the application to production, verify that the environment is configured correctly. Start by reviewing the infrastructure requirements: ensure the target cluster has enough CPU, memory, and storage capacity to run the services. Confirm that the container registry is reachable and that image pull secrets are in place. Check that the database migrations have been applied and that the schema version matches the application version. Validate TLS certificates are current and cover all public hostnames. Review the logging and observability stack so that metrics, traces, and logs can be collected without gaps. Run the end-to-end smoke tests against a staging environment that mirrors production. Ensure that feature flags are configured to hide unfinished functionality. Verify backups are scheduled and that a restore drill has been completed recently. Document the rollback plan and confirm the on-call rotation is aware of the release. Repeat these checks for every deployment to maintain a reliable production environment.

After the environment is verified, build the container image using the production Dockerfile. Push the image to the registry and tag it with the release version. Update the deployment manifests to reference the new image tag. Apply the manifests to the staging namespace and wait for all pods to become ready. Run the integration test suite against the staging deployment. If all tests pass, promote the image to the production registry and update the production manifests. Monitor the rollout using the cluster dashboard and verify that traffic is being served by the new version. Keep the previous release available for a quick rollback if error rates increase. Once the deployment is stable, notify the team and update the runbook with any new operational procedures. Remember to review resource utilization after peak traffic and scale the services as needed.
