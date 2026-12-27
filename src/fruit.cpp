#include "fruit.hpp"
#include "entity_shell.hpp"
#include "critter.hpp"

#include <algorithm>
#include <cmath>

using namespace codeframe;

const sf::Color Fruit::SENSE_COLOR = sf::Color( 0, 255, 0 ); // pure green, the food signal of the vision

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Fruit::Fruit( const std::string& name, const codeframe::Point2D<int>& position, const float energy, const float rotSeconds ) :
    ConstElement( name ),
    m_energy( energy ),
    m_rotSeconds( std::max( rotSeconds, 1.0F ) ),
    m_ageSeconds( 0.0F ),
    m_foodFactor( 1.0F ),
    m_eaten( false ),
    m_position( (float)position.X(), (float)position.Y() )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set( 0, 0 );
    shape->m_radius = RADIUS / sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                              (float)position.Y()/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.type           = b2_dynamicBody;
    GetDescriptor().BodyDef.linearDamping  = 2.5F;  // rolls a little when pushed, top view ground friction
    GetDescriptor().BodyDef.angularDamping = 2.5F;
    GetDescriptor().BodyDef.userData       = (void*)this;
    GetDescriptor().FixtureDef.shape       = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.density     = 0.5F;
    GetDescriptor().FixtureDef.friction    = 0.3F;
    GetDescriptor().FixtureDef.restitution = 0.2F;
    GetDescriptor().Color                  = SENSE_COLOR;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float Fruit::ScentStrength() const
{
    if (m_eaten == true)
    {
        return 0.0F;
    }
    // Builds up after the fall, fades while it rots
    const float ripening = std::clamp( m_ageSeconds / SCENT_BUILD_UP, 0.0F, 1.0F );
    return ripening * std::clamp( 1.0F - m_ageSeconds / m_rotSeconds, 0.0F, 1.0F );
}

/*****************************************************************************/
/**
  * @brief Follows the body, feeds the first touching creature or critter
 **
******************************************************************************/
void Fruit::synchronize( b2Body& body )
{
    m_position = sDescriptor::Meters2SFMLPixels( body.GetPosition() );

    if (m_eaten == true)
    {
        return;
    }

    for (b2ContactEdge* edge = body.GetContactList(); edge != nullptr; edge = edge->next)
    {
        if (edge->contact->IsTouching() == false)
        {
            continue;
        }

        PhysicsBody* otherBody = static_cast<PhysicsBody*>( edge->other->GetUserData() );
        EntityShell* shell     = dynamic_cast<EntityShell*>( otherBody );

        if ((EntityShell*)nullptr != shell)
        {
            shell->Energy().AddPlantFood( m_energy * m_foodFactor );
            m_eaten = true;
            break;
        }

        // Critters graze too, the zone does not change their meal
        Critter* critter = dynamic_cast<Critter*>( otherBody );

        if ((Critter*)nullptr != critter)
        {
            critter->Feed( m_energy );
            m_eaten = true;
            break;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Green, darker while it rots
 **
******************************************************************************/
void Fruit::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    if (m_eaten == true)
    {
        return;
    }

    const float fresh = std::clamp( 1.0F - m_ageSeconds / m_rotSeconds, 0.0F, 1.0F );

    sf::CircleShape shape( RADIUS );
    shape.setOrigin( { RADIUS, RADIUS } );
    shape.setPosition( m_position );
    shape.setFillColor( sf::Color( (uint8_t)(90.0F * (1.0F - fresh)), (uint8_t)(110.0F + 145.0F * fresh), 0 ) );
    target.draw( shape, states );
}

/*****************************************************************************/
/**
  * @brief Slow wander: the heading turns a little every step, against a wall
  *        or another body it turns away
 **
******************************************************************************/
void Fruit::Crawl( const float speed, std::mt19937& generator )
{
    static constexpr float PI = 3.14159265F;

    b2Body* body = GetDescriptor().Body;

    if ((m_eaten == true) || ((b2Body*)nullptr == body) || (speed <= 0.0F))
    {
        return;
    }

    std::normal_distribution<float> noise( 0.0F, TURN_NOISE );
    m_heading += noise( generator );

    m_slowSteps = (body->GetLinearVelocity().Length() < 0.3F * speed) ? (m_slowSteps + 1) : 0;

    if (m_slowSteps > STUCK_STEPS)
    {
        std::uniform_real_distribution<float> turn( 0.5F * PI, 1.5F * PI );
        m_heading  += turn( generator );
        m_slowSteps = 0;
    }

    const b2Vec2 wanted( speed * std::cos( m_heading ), speed * std::sin( m_heading ) );

    body->ApplyForceToCenter( (STEER_GAIN * body->GetMass()) * (wanted - body->GetLinearVelocity()), true );
}
