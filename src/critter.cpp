#include "critter.hpp"
#include "entity_shell.hpp"

#include <algorithm>
#include <cmath>

using namespace codeframe;

// Blue green: a weaker food signal (0.31) than fruit, creatures can tell them apart
const sf::Color Critter::SENSE_COLOR = sf::Color( 0, 200, 120 );

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Critter::Critter( const std::string& name, const sf::Vector2f& position, const float energy ) :
    ConstElement( name ),
    m_energy( energy ),
    m_meal( 0.0F ),
    m_eaten( false ),
    m_heading( std::fmod( 0.53F * position.x + 0.29F * position.y, 6.28318530718F ) ),
    m_slowSteps( 0 ),
    m_mood( Mood::WANDER ),
    m_position( position )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set( 0, 0 );
    shape->m_radius = RADIUS / sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position       = b2Vec2( position.x / sDescriptor::PIXELS_IN_METER, position.y / sDescriptor::PIXELS_IN_METER );
    GetDescriptor().BodyDef.type           = b2_dynamicBody;
    GetDescriptor().BodyDef.linearDamping  = 2.0F;
    GetDescriptor().BodyDef.fixedRotation  = true;
    GetDescriptor().BodyDef.userData       = (void*)this;
    GetDescriptor().FixtureDef.shape       = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.density     = 1.0F;
    GetDescriptor().FixtureDef.friction    = 0.2F;
    GetDescriptor().FixtureDef.restitution = 0.3F;
    GetDescriptor().Color                  = SENSE_COLOR;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool Critter::Live( const float hunger )
{
    m_energy -= std::max( hunger, 0.0F );
    return (m_energy > 0.0F);
}

/*****************************************************************************/
/**
  * @brief Flee: straight away from the creature with a little zig zag.
  *        Graze: to the fruit. Wander: a slowly turning heading. Against a
  *        wall it turns away
 **
******************************************************************************/
void Critter::Steer( const Mood mood, const sf::Vector2f& target, const float speed, std::mt19937& generator )
{
    static constexpr float PI = 3.14159265F;

    b2Body* body = GetDescriptor().Body;

    if (((b2Body*)nullptr == body) || (m_eaten == true))
    {
        return;
    }

    m_mood = mood;

    std::normal_distribution<float> noise( 0.0F, TURN_NOISE );

    switch (mood)
    {
        case Mood::FLEE:
            m_heading = std::atan2( m_position.y - target.y, m_position.x - target.x ) + 2.0F * noise( generator );
            break;
        case Mood::GRAZE:
            m_heading = std::atan2( target.y - m_position.y, target.x - m_position.x );
            break;
        default:
            m_heading += noise( generator );
            break;
    }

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

/*****************************************************************************/
/**
  * @brief Follows the body, the first touching creature eats it
 **
******************************************************************************/
void Critter::synchronize( b2Body& body )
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

        EntityShell* shell = dynamic_cast<EntityShell*>( static_cast<PhysicsBody*>( edge->other->GetUserData() ) );

        if ((EntityShell*)nullptr != shell)
        {
            shell->Energy().AddEnergy( m_meal );
            m_eaten = true;
            break;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Body and a tail against the heading, brighter when it runs
 **
******************************************************************************/
void Critter::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    if (m_eaten == true)
    {
        return;
    }

    const sf::Color fill = (m_mood == Mood::FLEE) ? sf::Color( 120, 255, 200 ) : sf::Color( 20, 170, 110 );

    const sf::Vertex tail[2] =
    {
        sf::Vertex{ m_position, fill },
        sf::Vertex{ m_position - 2.2F * RADIUS * sf::Vector2f( std::cos( m_heading ), std::sin( m_heading ) ), fill }
    };
    target.draw( tail, 2, sf::PrimitiveType::Lines, states );

    sf::CircleShape shape( RADIUS );
    shape.setOrigin( { RADIUS, RADIUS } );
    shape.setPosition( m_position );
    shape.setFillColor( fill );
    shape.setOutlineColor( sf::Color( 200, 255, 230 ) );
    shape.setOutlineThickness( 1.0F );
    target.draw( shape, states );
}
