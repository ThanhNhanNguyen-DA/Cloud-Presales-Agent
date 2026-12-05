import { existsSync } from "node:fs";

// The project's .env (API_KEYS, API_BASE_URL) sits one level up; read on the server only.
// `next` runs in ui/. Variables already set in the environment win.
if (existsSync("../.env")) process.loadEnvFile("../.env");

export default {};
