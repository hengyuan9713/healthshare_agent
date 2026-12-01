# syntax=docker/dockerfile:1.7
FROM eclipse-temurin:17.0.21.1_2-jre-jammy

LABEL org.opencontainers.image.title="HealthShare pinned Synthea generator"
LABEL org.opencontainers.image.version="4.0.0"
LABEL org.opencontainers.image.revision="0185c09ea9d10a822c6f5f3ef9bdcbcbe960c813"
LABEL org.healthshare-rag.synthea.release-jar-sha256="ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1"

ADD --checksum=sha256:ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1 \
    https://github.com/synthetichealth/synthea/releases/download/v4.0.0/synthea-with-dependencies.jar \
    /opt/synthea/synthea-with-dependencies.jar
RUN chmod 0444 /opt/synthea/synthea-with-dependencies.jar

WORKDIR /opt/synthea
ENTRYPOINT ["java", "-jar", "/opt/synthea/synthea-with-dependencies.jar"]
