package de.arbeitsagentur.order.pact;

import au.com.dius.pact.consumer.MockServer;
import au.com.dius.pact.consumer.dsl.PactDslJsonBody;
import au.com.dius.pact.consumer.dsl.PactDslWithProvider;
import au.com.dius.pact.consumer.junit5.PactConsumerTestExt;
import au.com.dius.pact.consumer.junit5.PactTestFor;
import au.com.dius.pact.core.model.RequestResponsePact;
import au.com.dius.pact.core.model.annotations.Pact;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.springframework.http.*;
import org.springframework.web.client.RestTemplate;

import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Pact Consumer Test – verifies that the order-service REST client
 * produces a contract that the provider must honour.
 *
 * The generated pact JSON lands in target/pacts/ and can be published
 * to a Pact Broker for provider verification.
 */
@ExtendWith(PactConsumerTestExt.class)
@PactTestFor(providerName = "order-service")
class OrderApiConsumerPactTest {

    @Pact(consumer = "order-ui")
    public RequestResponsePact createOrderPact(PactDslWithProvider builder) {
        return builder
                .given("no orders exist")
                .uponReceiving("a request to create an order")
                    .method("POST")
                    .path("/api/v1/orders")
                    .headers(Map.of("Content-Type", "application/json"))
                    .body(new PactDslJsonBody()
                            .stringType("customerId", "C-001")
                            .stringType("productId", "P-999")
                            .integerType("quantity", 2)
                            .decimalType("totalPrice", 49.99))
                .willRespondWith()
                    .status(201)
                    .headers(Map.of("Content-Type", "application/json"))
                    .body(new PactDslJsonBody()
                            .stringType("id")
                            .stringType("customerId", "C-001")
                            .stringType("productId", "P-999")
                            .integerType("quantity", 2)
                            .decimalType("totalPrice", 49.99)
                            .stringType("status", "PENDING"))
                .toPact();
    }

    @Test
    @PactTestFor(pactMethod = "createOrderPact")
    void testCreateOrder(MockServer mockServer) {
        RestTemplate rest = new RestTemplate();
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        String body = """
                {"customerId":"C-001","productId":"P-999","quantity":2,"totalPrice":49.99}
                """;

        ResponseEntity<Map> response = rest.exchange(
                mockServer.getUrl() + "/api/v1/orders",
                HttpMethod.POST,
                new HttpEntity<>(body, headers),
                Map.class
        );

        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.CREATED);
        assertThat(response.getBody()).containsKey("id");
        assertThat(response.getBody().get("status")).isEqualTo("PENDING");
    }
}
