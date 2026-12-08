package de.arbeitsagentur.order.kafka;

import de.arbeitsagentur.order.model.Order;
import de.arbeitsagentur.order.model.OrderStatus;
import io.micrometer.core.instrument.MeterRegistry;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.kafka.support.KafkaHeaders;
import org.springframework.messaging.handler.annotation.Header;
import org.springframework.messaging.handler.annotation.Payload;
import org.springframework.stereotype.Component;

/**
 * Listens to the {@code orders} topic and processes incoming order events.
 * A real implementation would persist / forward; here we log + meter.
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class OrderConsumer {

    private final MeterRegistry meterRegistry;

    @KafkaListener(
            topics = "${kafka.topics.orders:orders}",
            groupId = "${spring.kafka.consumer.group-id:order-service-group}",
            containerFactory = "kafkaListenerContainerFactory"
    )
    public void consume(
            @Payload Order order,
            @Header(KafkaHeaders.RECEIVED_PARTITION) int partition,
            @Header(KafkaHeaders.OFFSET) long offset) {

        log.info("Received order [id={}, status={}, partition={}, offset={}]",
                order.getId(), order.getStatus(), partition, offset);

        meterRegistry.counter("order.consumed",
                "status", order.getStatus().name()).increment();

        // Business logic: e.g. confirm pending orders
        if (order.getStatus() == OrderStatus.PENDING) {
            log.info("Order [id={}] auto-confirmed by consumer", order.getId());
        }
    }
}
