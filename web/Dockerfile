# Build the React app to static files, then serve them with nginx.
FROM node:22-alpine AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# Not a secret: the address the BROWSER uses to reach the Agent API.
ARG VITE_API_URL=http://localhost:8002
ENV VITE_API_URL=$VITE_API_URL
RUN npx vite build

FROM nginx:alpine
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 80
