# Next.js UI. Build context: repo root (see deploy/docker-compose.yml); ignores: ui.Dockerfile.dockerignore.
FROM node:22-alpine
WORKDIR /srv
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build && chown -R node /srv/.next
USER node
ENV NODE_ENV=production
EXPOSE 8501
# package.json "start" binds 127.0.0.1, which is unreachable from other containers.
CMD ["node", "node_modules/next/dist/bin/next", "start", "-H", "0.0.0.0", "-p", "8501"]
