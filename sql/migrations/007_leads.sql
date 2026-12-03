-- Migration 007 — sales leads: contact / consultation booking and configuration requests
-- (run after 006; idempotent). Contains personal data (name, email, phone): backend
-- (service_role) only, RLS on with no policies for anon/authenticated.

BEGIN;

CREATE TABLE IF NOT EXISTS public.cloud_leads (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    kind VARCHAR(20) NOT NULL CHECK (kind IN ('contact', 'config')),
    name TEXT NOT NULL,
    company TEXT,
    email TEXT,
    phone TEXT,
    preferred_time TIMESTAMP WITH TIME ZONE,   -- requested consultation slot
    note TEXT,
    requirements JSONB NOT NULL DEFAULT '{}'::jsonb,   -- configuration needs as entered
    sizing JSONB,                                      -- calculator results for those needs
    session_id TEXT,
    submitted_by TEXT,                                 -- API key label
    status VARCHAR(20) NOT NULL DEFAULT 'new'
        CHECK (status IN ('new', 'contacted', 'scheduled', 'closed')),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT timezone('utc'::text, now()),
    CHECK (email IS NOT NULL OR phone IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_cloud_leads_created ON public.cloud_leads (created_at DESC);

ALTER TABLE public.cloud_leads ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.cloud_leads FROM PUBLIC, anon, authenticated;
GRANT ALL ON public.cloud_leads TO service_role;

COMMIT;
