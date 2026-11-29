# SDKs

## Official SDKs

Orbitra maintains official SDKs for Python, JavaScript (including TypeScript types) and Go. Official SDKs are covered by Orbitra support.

## Community SDKs

Community-maintained SDKs exist for Java and Ruby. They are not reviewed by Orbitra, and issues with them are not handled by Orbitra support.

## Batching

The official SDKs buffer events and send a batch every 10 seconds or as soon as 500 events are queued, whichever comes first.

## Retries

On network errors and on ORB-5031 responses, the official SDKs retry with exponential backoff and keep at most 10,000 unsent events in memory.
