package de.arbeitsagentur.order.kafka;

import de.arbeitsagentur.order.model.Order;
import io.micrometer.core.instrument.MeterRegistry;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.kafka.support.SendResult;
import org.springframework.stereotype.Component;

import java.util.concurrent.CompletableFuture;

/**
 * Publishes {@link Order} events to the configured Kafka topic.
 * Each successful / failed send is tracked as a Micrometer counter
 * so that Prometheus + Grafana can display throughput metrics.
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class OrderProducer {

    private final KafkaTemplate<String, Order> kafkaTemplate;
    private final MeterRegistry meterRegistry;

    @Value("${kafka.topics.orders:orders}")
    private String ordersTopic;

    public CompletableFuture<SendResult<String, Order>> send(Order order) {
        log.info("Publishing order [id={}] to topic '{}'", order.getId(), ordersTopic);

        CompletableFuture<SendResult<String, Order>> future =
                kafkaTemplate.send(ordersTopic, order.getId(), order);

        future.whenComplete((result, ex) -> {
            if (ex == null) {
                meterRegistry.counter("order.published.success").increment();
                log.info("Order [id={}] published – partition={}, offset={}",
                        order.getId(),
                        result.getRecordMetadata().partition(),
                        result.getRecordMetadata().offset());
            } else {
                meterRegistry.counter("order.published.failure").increment();
                log.error("Failed to publish order [id={}]", order.getId(), ex);
            }
        });

        return future;
    }
}
