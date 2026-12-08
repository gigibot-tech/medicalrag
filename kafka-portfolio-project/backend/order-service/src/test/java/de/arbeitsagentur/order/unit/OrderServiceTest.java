package de.arbeitsagentur.order.unit;

import de.arbeitsagentur.order.kafka.OrderProducer;
import de.arbeitsagentur.order.model.CreateOrderRequest;
import de.arbeitsagentur.order.model.Order;
import de.arbeitsagentur.order.model.OrderStatus;
import de.arbeitsagentur.order.service.OrderService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.math.BigDecimal;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class OrderServiceTest {

    @Mock
    private OrderProducer orderProducer;

    private OrderService orderService;

    @BeforeEach
    void setUp() {
        when(orderProducer.send(any())).thenReturn(CompletableFuture.completedFuture(null));
        orderService = new OrderService(orderProducer);
    }

    @Test
    void createOrder_shouldPersistAndPublish() {
        CreateOrderRequest req = new CreateOrderRequest("C-1", "P-1", 3, new BigDecimal("29.99"));

        Order result = orderService.createOrder(req);

        assertThat(result.getId()).isNotBlank();
        assertThat(result.getStatus()).isEqualTo(OrderStatus.PENDING);
        assertThat(orderService.findAll()).hasSize(1);
        verify(orderProducer, times(1)).send(any(Order.class));
    }

    @Test
    void updateStatus_shouldUpdateAndPublish() {
        CreateOrderRequest req = new CreateOrderRequest("C-2", "P-2", 1, new BigDecimal("9.99"));
        Order order = orderService.createOrder(req);

        Optional<Order> updated = orderService.updateStatus(order.getId(), OrderStatus.CONFIRMED);

        assertThat(updated).isPresent();
        assertThat(updated.get().getStatus()).isEqualTo(OrderStatus.CONFIRMED);
        verify(orderProducer, times(2)).send(any(Order.class)); // create + update
    }

    @Test
    void findById_unknownId_shouldReturnEmpty() {
        assertThat(orderService.findById("unknown-id")).isEmpty();
    }

    @Test
    void deleteOrder_shouldRemoveFromStore() {
        CreateOrderRequest req = new CreateOrderRequest("C-3", "P-3", 5, new BigDecimal("99.95"));
        Order order = orderService.createOrder(req);

        boolean deleted = orderService.deleteOrder(order.getId());

        assertThat(deleted).isTrue();
        assertThat(orderService.findAll()).isEmpty();
    }
}
