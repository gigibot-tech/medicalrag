package de.arbeitsagentur.order.service;

import de.arbeitsagentur.order.kafka.OrderProducer;
import de.arbeitsagentur.order.model.CreateOrderRequest;
import de.arbeitsagentur.order.model.Order;
import de.arbeitsagentur.order.model.OrderStatus;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Order business logic.
 * Uses an in-memory store for demo purposes; swap for a real repository in production.
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class OrderService {

    private final OrderProducer orderProducer;

    // In-memory store (ConcurrentHashMap for thread safety)
    private final Map<String, Order> store = new ConcurrentHashMap<>();

    public Order createOrder(CreateOrderRequest req) {
        Order order = Order.create(
                req.customerId(),
                req.productId(),
                req.quantity(),
                req.totalPrice()
        );
        store.put(order.getId(), order);
        orderProducer.send(order);
        log.info("Order created [id={}]", order.getId());
        return order;
    }

    public List<Order> findAll() {
        return new ArrayList<>(store.values());
    }

    public Optional<Order> findById(String id) {
        return Optional.ofNullable(store.get(id));
    }

    public Optional<Order> updateStatus(String id, OrderStatus status) {
        return findById(id).map(order -> {
            order.setStatus(status);
            store.put(id, order);
            orderProducer.send(order);
            log.info("Order [id={}] status updated to {}", id, status);
            return order;
        });
    }

    public boolean deleteOrder(String id) {
        return store.remove(id) != null;
    }
}
