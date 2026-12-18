package com.devpilot.config;

import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Component;

import java.util.List;

/**
 * Utility component that wraps VectorStore.add() with manual retry-with-backoff
 * for 429 / RESOURCE_EXHAUSTED rate-limit errors.
 *
 * Spring AI 1.0 marks 429 as NonTransientAiException (non-retryable by the built-in
 * retry template), so we handle it here instead of wrapping the VectorStore bean
 * (which would conflict with pgvector's @ConditionalOnMissingBean).
 */
@Component
@Slf4j
public class EmbeddingRetryConfig {

    private static final int MAX_RETRIES = 5;
    private static final long INITIAL_BACKOFF_MS = 4_000; // 4 s — just above API's "retry in 3s"

    /**
     * Add documents to the vector store with exponential-backoff retry on rate limits.
     */
    public void addWithRetry(VectorStore vectorStore, List<Document> documents) {
        long backoff = INITIAL_BACKOFF_MS;
        for (int attempt = 1; attempt <= MAX_RETRIES; attempt++) {
            try {
                vectorStore.add(documents);
                return;
            } catch (Exception e) {
                String msg = e.getMessage() != null ? e.getMessage() : "";
                boolean isRateLimit = msg.contains("429") || msg.contains("RESOURCE_EXHAUSTED")
                        || msg.contains("quota");
                if (isRateLimit && attempt < MAX_RETRIES) {
                    log.warn("Rate limit hit (attempt {}/{}). Waiting {}s before retry…",
                            attempt, MAX_RETRIES, backoff / 1000);
                    try {
                        Thread.sleep(backoff);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        throw new RuntimeException("Interrupted during rate-limit backoff", ie);
                    }
                    backoff = Math.min(backoff * 2, 30_000); // cap at 30 s
                } else {
                    throw e;
                }
            }
        }
    }
}
